"""
Super Resolution (Auto RTX / ROCm)
----------------------------------
Unified cross-platform super-resolution node that auto-detects the active GPU platform:
- NVIDIA RTX (CUDA + nvidia-vfx): runs NVIDIA RTX Video Super Resolution (nvvfx.VideoSuperRes).
- AMD ROCm / non-RTX / fallback: runs fast batched FP16/BF16 Spandrel neural models
  (SPAN, RealPLKSR, Compact, NAFNet, SCUNet, etc.) with automatic OOM tile fallback.

Matches LC RTX Super Resolution's 4 modes (upscale, upscale (clean source), denoise, deblur)
and (image, mask, width, height) outputs so workflows run unchanged on both NVIDIA and AMD boxes.
"""

from __future__ import annotations

import contextlib
import logging
import math

import torch
import torch.nn.functional as F
from spandrel import ImageModelDescriptor, ModelLoader
from typing_extensions import override

import comfy.model_management
import comfy.model_patcher
import comfy.utils
import folder_paths
from comfy_api.latest import ComfyExtension, io

try:
    import comfy.storage as _comfy_storage
except ImportError:
    _comfy_storage = None

_WIRED_MODEL = "(use wired upscale_model)"
_SAME_AS_MAIN = "(same as model_name)"
_BACKENDS = ["auto", "nvidia_rtx", "spandrel"]
_MODES = {
    "upscale": "",
    "upscale (clean source)": "HIGHBITRATE_",
    "denoise": "DENOISE_",
    "deblur": "DEBLUR_",
}
_RTX_QUALITIES = ["LOW", "MEDIUM", "HIGH", "ULTRA"]
_PRECISIONS = ["auto", "fp16", "bf16", "fp32"]
_RESIZE_METHODS = ["bicubic", "area", "bilinear", "lanczos"]

# Reuse loaded nvvfx effect handles per (device_index, quality, ow, oh) on NVIDIA:
# closing VideoSuperRes has hung on RTX 50-series drivers and reuse avoids ~1.5 s reload overhead.
_NV_EFFECTS: dict[tuple[int, str, int, int], object] = {}


def _is_rocm() -> bool:
    return bool(getattr(torch.version, "hip", None))


def _import_nvvfx():
    try:
        import nvvfx
    except Exception:
        return None, None
    levels = getattr(nvvfx, "QualityLevel", None) or getattr(getattr(nvvfx, "effects", None), "QualityLevel", None)
    if levels is None:
        return None, None
    return nvvfx, levels


def _nvidia_rtx_available(device: torch.device) -> bool:
    if device.type != "cuda" or _is_rocm():
        return False
    nv, _ = _import_nvvfx()
    return nv is not None


def _resolve_backend(backend: str, device: torch.device) -> str:
    if backend == "nvidia_rtx":
        if not _nvidia_rtx_available(device):
            raise RuntimeError(
                "[Super Resolution] nvidia_rtx backend requested, but requires an NVIDIA RTX GPU with nvidia-vfx installed."
            )
        return "nvidia_rtx"
    if backend == "spandrel":
        return "spandrel"
    return "nvidia_rtx" if _nvidia_rtx_available(device) else "spandrel"


def _load_upscale_model(model_name: str) -> ImageModelDescriptor:
    model_path = folder_paths.get_full_path_or_raise("upscale_models", model_name)
    sd = comfy.utils.load_torch_file(model_path, safe_load=True)
    if "module.layers.0.residual_group.blocks.0.norm1.weight" in sd:
        sd = comfy.utils.state_dict_prefix_replace(sd, {"module.": ""})
    out = ModelLoader().load_from_state_dict(sd).eval()
    if not isinstance(out, ImageModelDescriptor):
        raise ValueError(f"[Super Resolution] '{model_name}' is not a single-image upscale model.")
    core_patcher = getattr(comfy.model_patcher, "CoreModelPatcher", None)
    if core_patcher is not None:
        kwargs = {
            "load_device": comfy.model_management.get_torch_device(),
            "offload_device": comfy.model_management.unet_offload_device(),
        }
        if _comfy_storage is not None and hasattr(_comfy_storage, "state_dict_fast_disk"):
            kwargs["fast_disk"] = _comfy_storage.state_dict_fast_disk(sd)
        out.patcher = core_patcher(out.model, **kwargs)
    return out


def _resolve_amp_dtype(precision: str, device: torch.device, upscale_model) -> torch.dtype | None:
    if precision == "fp32":
        return None
    if precision == "fp16":
        return None if device.type == "cpu" else torch.float16
    if precision == "bf16":
        return torch.bfloat16
    if device.type == "cuda":
        if getattr(upscale_model, "supports_half", False):
            return torch.float16
        if getattr(upscale_model, "supports_bfloat16", False):
            return torch.bfloat16
    return None


def _resize_bchw(x: torch.Tensor, width: int, height: int, method: str) -> torch.Tensor:
    if x.shape[-1] == width and x.shape[-2] == height:
        return x
    if method in ("bicubic", "bilinear"):
        downscaling = width < x.shape[-1] or height < x.shape[-2]
        return F.interpolate(
            x,
            size=(height, width),
            mode=method,
            align_corners=False,
            antialias=downscaling,
        )
    return comfy.utils.common_upscale(x, width, height, method, "disabled")


def _resize_mask(mask: torch.Tensor | None, batch: int, width: int, height: int) -> torch.Tensor:
    if mask is None:
        return torch.zeros((batch, height, width), dtype=torch.float32)
    m = mask if mask.dim() == 3 else mask.unsqueeze(0)
    return F.interpolate(
        m.unsqueeze(1).float(),
        size=(height, width),
        mode="bilinear",
        align_corners=False,
    ).squeeze(1)


def _target_size(w: int, h: int, same: bool, scale: float, megapixels: float, max_scale: float) -> tuple[int, int]:
    if same:
        return w, h
    if megapixels > 0.0:
        k = min(max_scale, max(1.0, math.sqrt(megapixels * 1e6 / (w * h))))
        return max(1, round(w * k)), max(1, round(h * k))
    return max(1, round(w * scale)), max(1, round(h * scale))


def _nv_effect(nv, level, key: tuple[int, str, int, int]):
    effect = _NV_EFFECTS.get(key)
    if effect is None:
        index, _, ow, oh = key
        try:
            ctx = nv.VideoSuperRes(quality=level, device=index)
        except TypeError:
            ctx = nv.VideoSuperRes(level)
        effect = ctx.__enter__()
        effect.output_width, effect.output_height = ow, oh
        effect.load()
        _NV_EFFECTS[key] = effect
    return effect


def _run_nvidia_rtx(
    image: torch.Tensor,
    mode: str,
    rtx_quality: str,
    ow: int,
    oh: int,
    strength: float,
    device: torch.device,
) -> torch.Tensor:
    nv, levels = _import_nvvfx()
    if nv is None:
        raise RuntimeError("[Super Resolution] nvidia-vfx is not available.")

    level_name = _MODES[mode] + rtx_quality
    if level_name not in levels.__members__:
        raise ValueError(f"[Super Resolution] Installed nvidia-vfx does not support '{level_name}'.")

    b, h, w, c = image.shape
    same = mode in ("denoise", "deblur")
    nv_w = max(8, -(-(w if same else ow) // 8) * 8)
    nv_h = max(8, -(-(h if same else oh) // 8) * 8)
    index = device.index if device.index is not None else torch.cuda.current_device()
    key = (index, level_name, nv_w, nv_h)

    out_device = comfy.model_management.intermediate_device()
    out_dtype = comfy.model_management.intermediate_dtype()
    out = torch.empty((b, oh, ow, c), device=out_device, dtype=out_dtype)

    try:
        with torch.cuda.device(device):
            effect = _nv_effect(nv, levels[level_name], key)
            pbar = comfy.utils.ProgressBar(b) if b > 1 else None
            for k in range(b):
                comfy.model_management.throw_exception_if_processing_interrupted()
                frame_rgb = image[k, ..., :3].movedim(-1, 0).to(device=device, dtype=torch.float32).clamp(0.0, 1.0)
                inp = frame_rgb
                if same and (nv_w, nv_h) != (w, h):
                    inp = F.pad(inp.unsqueeze(0), (0, nv_w - w, 0, nv_h - h), mode="replicate")[0]
                inp = inp.contiguous()

                res = effect.run(inp)
                y = torch.from_dlpack(res.image).clone().unsqueeze(0)
                del res, inp

                if same:
                    y = y[:, :, :h, :w]
                elif (nv_w, nv_h) != (ow, oh):
                    y = _resize_bchw(y.float(), ow, oh, "bicubic")

                if strength < 1.0:
                    plain = _resize_bchw(frame_rgb.unsqueeze(0), ow, oh, "bicubic")
                    y = torch.lerp(plain, y.float(), float(strength))

                y = y[0].clamp(0.0, 1.0).movedim(0, -1)
                if c > 3:
                    extra = F.interpolate(
                        image[k, ..., 3:].movedim(-1, 0).unsqueeze(0).to(device=y.device, dtype=torch.float32),
                        size=(oh, ow),
                        mode="bilinear",
                        align_corners=False,
                    )[0].movedim(0, -1)
                    y = torch.cat((y, extra), dim=-1)

                out[k] = y.to(device=out_device, dtype=out_dtype)
                del y, frame_rgb
                if pbar is not None:
                    pbar.update(1)
    except comfy.model_management.InterruptProcessingException:
        raise
    except Exception:
        _NV_EFFECTS.pop(key, None)
        raise

    return out


def _pad_and_run_spandrel(
    upscale_model,
    x: torch.Tensor,
    model_scale: float,
    model_dtype: torch.dtype,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> torch.Tensor:
    th, tw = x.shape[-2], x.shape[-1]
    target_h, target_w = th, tw
    sr = getattr(upscale_model, "size_requirements", None)
    if sr is not None:
        minimum = int(getattr(sr, "minimum", 0) or 0)
        mult = int(getattr(sr, "multiple_of", 1) or 1)
        square = bool(getattr(sr, "square", False))
        if minimum > 0:
            target_h = max(target_h, minimum)
            target_w = max(target_w, minimum)
        if mult > 1:
            target_h = -(-target_h // mult) * mult
            target_w = -(-target_w // mult) * mult
        if square:
            side = max(target_h, target_w)
            target_h = side
            target_w = side

    pad_h = target_h - th
    pad_w = target_w - tw
    inp = x.to(device=device, dtype=model_dtype)
    if pad_h > 0 or pad_w > 0:
        pad_mode = "reflect" if (pad_h < th and pad_w < tw) else "replicate"
        inp = F.pad(inp, (0, pad_w, 0, pad_h), mode=pad_mode)

    ctx = (
        torch.amp.autocast(device_type=device.type, dtype=amp_dtype)
        if (amp_dtype is not None and amp_dtype != model_dtype and device.type in ("cuda", "cpu", "xpu"))
        else contextlib.nullcontext()
    )
    with ctx:
        y = upscale_model(inp)

    if pad_h > 0 or pad_w > 0:
        y = y[:, :, : round(th * model_scale), : round(tw * model_scale)]
    return y


def _run_spandrel(
    image: torch.Tensor,
    upscale_model,
    ow: int,
    oh: int,
    strength: float,
    precision: str,
    batch_size: int,
    tile_size: int,
    tile_overlap: int,
    resize_method: str,
) -> torch.Tensor:
    b, h, w, c = image.shape
    model_scale = float(getattr(upscale_model, "scale", 1.0) or 1.0)

    patcher = getattr(upscale_model, "patcher", None)
    if patcher is not None:
        device = patcher.load_device
        tile_est = tile_size if tile_size > 0 else max(h, w)
        memory_required = (tile_est * tile_est * 3) * image.element_size() * max(model_scale, 1.0) * 64.0
        memory_required += min(batch_size, b) * h * w * c * image.element_size() * max(model_scale * model_scale, 1.0)
        comfy.model_management.load_models_gpu([patcher], memory_required=memory_required, force_full_load=True)
    else:
        device = comfy.model_management.get_torch_device()
        upscale_model.to(device)

    inner = getattr(upscale_model, "model", upscale_model)
    first_param = next(inner.parameters(), None) if hasattr(inner, "parameters") else None
    model_dtype = first_param.dtype if first_param is not None else torch.float32
    amp_dtype = _resolve_amp_dtype(precision, device, upscale_model)

    out_device = comfy.model_management.intermediate_device()
    out_dtype = comfy.model_management.intermediate_dtype()
    out = torch.empty((b, oh, ow, c), device=out_device, dtype=out_dtype)

    def _run_tile(tile_x: torch.Tensor) -> torch.Tensor:
        return _pad_and_run_spandrel(upscale_model, tile_x, model_scale, model_dtype, device, amp_dtype)

    pbar = comfy.utils.ProgressBar(b) if b > 1 else None
    cur_batch = min(batch_size, b)
    cur_tile = tile_size
    start = 0

    try:
        while start < b:
            comfy.model_management.throw_exception_if_processing_interrupted()
            end = min(b, start + cur_batch)
            chunk = image[start:end]
            chunk_rgb = chunk[..., :3].movedim(-1, 1).contiguous()

            try:
                if cur_tile <= 0 or (w <= cur_tile and h <= cur_tile):
                    y = _run_tile(chunk_rgb)
                else:
                    y = comfy.utils.tiled_scale(
                        chunk_rgb,
                        _run_tile,
                        tile_x=cur_tile,
                        tile_y=cur_tile,
                        overlap=min(tile_overlap, max(0, cur_tile // 4)),
                        upscale_amount=model_scale,
                        out_channels=3,
                        output_device=out_device,
                    )
            except Exception as e:
                comfy.model_management.raise_non_oom(e)
                comfy.model_management.soft_empty_cache()
                if cur_batch > 1:
                    cur_batch = max(1, cur_batch // 2)
                    continue
                if cur_tile <= 0:
                    half = (max(h, w) // 128) * 64
                    cur_tile = min(1024, half)
                else:
                    cur_tile //= 2
                if cur_tile < 128:
                    raise
                continue

            y = _resize_bchw(y.float(), ow, oh, resize_method)
            if strength < 1.0:
                src_gpu = chunk_rgb.to(device=y.device, dtype=torch.float32)
                plain = _resize_bchw(src_gpu, ow, oh, "bicubic")
                y = torch.lerp(plain, y, float(strength))
            y = y.clamp(0.0, 1.0).movedim(1, -1)

            if c > 3:
                extra = F.interpolate(
                    chunk[..., 3:].movedim(-1, 1).to(device=y.device, dtype=torch.float32),
                    size=(oh, ow),
                    mode="bilinear",
                    align_corners=False,
                ).movedim(1, -1)
                y = torch.cat((y, extra), dim=-1)

            out[start:end] = y.to(device=out_device, dtype=out_dtype)
            del y
            if pbar is not None:
                pbar.update(end - start)
            start = end
    finally:
        if patcher is None:
            upscale_model.cpu()

    return out


def _select_spandrel_model(mode: str, model_name: str, denoise_model: str, deblur_model: str, upscale_model):
    chosen_name = model_name
    if mode == "denoise" and denoise_model != _SAME_AS_MAIN:
        chosen_name = denoise_model
        upscale_model = None
    elif mode == "deblur" and deblur_model != _SAME_AS_MAIN:
        chosen_name = deblur_model
        upscale_model = None

    if upscale_model is not None:
        return upscale_model
    if chosen_name == _WIRED_MODEL:
        return None
    return _load_upscale_model(chosen_name)


class SuperResolutionAuto(io.ComfyNode):
    @classmethod
    def define_schema(cls) -> io.Schema:
        installed = folder_paths.get_filename_list("upscale_models")
        models = [_WIRED_MODEL] + installed
        restore_models = [_SAME_AS_MAIN] + installed
        return io.Schema(
            node_id="SuperResolutionAuto",
            display_name="Super Resolution (Auto RTX / ROCm) ⚡",
            category="image/upscaling",
            search_aliases=[
                "amd",
                "radeon",
                "rocm",
                "nvidia",
                "rtx",
                "vsr",
                "super resolution",
                "video upscale",
            ],
            description=(
                "Cross-platform super-resolution node that auto-detects NVIDIA RTX (nvidia-vfx) vs "
                "AMD ROCm / other GPUs (batched FP16/BF16 Spandrel models). Supports upscale, clean-source "
                "upscale, denoise, and deblur with identical outputs across platforms."
            ),
            inputs=[
                io.Image.Input("image", tooltip="A single image or batch of video frames."),
                io.Combo.Input(
                    "backend",
                    options=_BACKENDS,
                    default="auto",
                    tooltip="auto: NVIDIA RTX VSR when available, otherwise Spandrel (AMD ROCm / fallback).",
                ),
                io.Combo.Input(
                    "mode",
                    options=list(_MODES),
                    default="upscale",
                    tooltip=(
                        "upscale: enlarge compressed images/video.\n"
                        "upscale (clean source): enlarge lossless/high-bitrate sources.\n"
                        "denoise: same-size noise/compression cleanup.\n"
                        "deblur: same-size sharpening/deblurring."
                    ),
                ),
                io.Combo.Input(
                    "rtx_quality",
                    options=_RTX_QUALITIES,
                    default="ULTRA",
                    tooltip="NVIDIA RTX VSR quality tier (used when backend resolves to nvidia_rtx).",
                ),
                io.Combo.Input(
                    "model_name",
                    options=models,
                    default=models[0],
                    tooltip="Spandrel model for AMD ROCm / spandrel backend. Ignored on nvidia_rtx or when upscale_model is wired.",
                ),
                io.Combo.Input(
                    "denoise_model",
                    options=restore_models,
                    default=_SAME_AS_MAIN,
                    tooltip="Optional 1x denoise model (e.g. 1xDeNoise_realplksr_otf) used in denoise mode on Spandrel/ROCm.",
                ),
                io.Combo.Input(
                    "deblur_model",
                    options=restore_models,
                    default=_SAME_AS_MAIN,
                    tooltip="Optional 1x deblur model (e.g. NAFNet-GoPro-width64, 1x-Focus) used in deblur mode on Spandrel/ROCm.",
                ),
                io.Float.Input(
                    "scale",
                    default=2.0,
                    min=1.0,
                    max=4.0,
                    step=0.05,
                    tooltip="Width and height multiplier for upscale modes. Ignored by denoise/deblur or when megapixels > 0.",
                ),
                io.Float.Input(
                    "megapixels",
                    default=0.0,
                    min=0.0,
                    max=64.0,
                    step=0.1,
                    tooltip="Target output megapixels in upscale modes (aspect ratio preserved). 0 = use scale.",
                ),
                io.Float.Input(
                    "strength",
                    default=1.0,
                    min=0.0,
                    max=1.0,
                    step=0.05,
                    tooltip="1.0 = full neural output. Lower blends toward a plain bicubic resize. 0.0 skips the model.",
                ),
                io.Combo.Input(
                    "precision",
                    options=_PRECISIONS,
                    default="auto",
                    advanced=True,
                    tooltip="Spandrel backend precision (auto picks FP16/BF16 on GPU when supported).",
                ),
                io.Int.Input(
                    "batch_size",
                    default=4,
                    min=1,
                    max=64,
                    step=1,
                    advanced=True,
                    tooltip="Spandrel backend frames per GPU pass (automatically halved on OOM).",
                ),
                io.Int.Input(
                    "tile_size",
                    default=0,
                    min=0,
                    max=2048,
                    step=64,
                    advanced=True,
                    tooltip="Spandrel backend tile size. 0 = full-frame with auto-tile fallback on OOM.",
                ),
                io.Int.Input(
                    "tile_overlap",
                    default=32,
                    min=0,
                    max=256,
                    step=8,
                    advanced=True,
                    tooltip="Spandrel backend tile overlap in pixels when tiling is active.",
                ),
                io.Combo.Input(
                    "resize_method",
                    options=_RESIZE_METHODS,
                    default="bicubic",
                    advanced=True,
                    tooltip="Spandrel backend resampling filter when matching exact target size.",
                ),
                io.Mask.Input(
                    "mask",
                    optional=True,
                    tooltip="Optional mask resized bilinearly to match the output dimensions.",
                ),
                io.UpscaleModel.Input(
                    "upscale_model",
                    optional=True,
                    tooltip="Optional preloaded UPSCALE_MODEL (from Load Upscale Model) for Spandrel/ROCm.",
                ),
            ],
            outputs=[
                io.Image.Output(id="image", display_name="image", tooltip="The super-resolved image or video batch."),
                io.Mask.Output(id="mask", display_name="mask", tooltip="The resized mask (empty zeros when unwired)."),
                io.Int.Output(id="width", display_name="width", tooltip="Output width."),
                io.Int.Output(id="height", display_name="height", tooltip="Output height."),
            ],
        )

    @classmethod
    def execute(
        cls,
        image: torch.Tensor,
        backend: str,
        mode: str,
        rtx_quality: str,
        model_name: str,
        denoise_model: str,
        deblur_model: str,
        scale: float,
        megapixels: float,
        strength: float,
        precision: str,
        batch_size: int,
        tile_size: int,
        tile_overlap: int,
        resize_method: str,
        mask: torch.Tensor | None = None,
        upscale_model=None,
    ) -> io.NodeOutput:
        b, h, w, _ = image.shape
        same = mode in ("denoise", "deblur")

        if strength <= 0.0:
            ow, oh = _target_size(w, h, same, scale, megapixels, max_scale=4.0)
            if (ow, oh) == (w, h):
                out = image
            else:
                out = (
                    _resize_bchw(image.movedim(-1, 1).float(), ow, oh, resize_method)
                    .clamp(0.0, 1.0)
                    .movedim(1, -1)
                    .to(image.dtype)
                )
            return io.NodeOutput(out, _resize_mask(mask, b, ow, oh), int(ow), int(oh))

        device = comfy.model_management.get_torch_device()
        selected = _resolve_backend(backend, device)

        if selected == "nvidia_rtx":
            ow, oh = _target_size(w, h, same, scale, megapixels, max_scale=4.0)
            logging.info("[Super Resolution] backend=nvidia_rtx mode=%s quality=%s %dx%d->%dx%d", mode, rtx_quality, w, h, ow, oh)
            try:
                out = _run_nvidia_rtx(image, mode, rtx_quality, ow, oh, strength, device)
                return io.NodeOutput(out, _resize_mask(mask, b, ow, oh), int(ow), int(oh))
            except comfy.model_management.InterruptProcessingException:
                raise
            except Exception as e:
                if backend != "auto":
                    raise
                fallback_model = _select_spandrel_model(mode, model_name, denoise_model, deblur_model, upscale_model)
                if fallback_model is None:
                    raise RuntimeError(
                        f"[Super Resolution] NVIDIA RTX VSR failed ({e}) and no Spandrel fallback model is configured."
                    ) from e
                logging.warning("[Super Resolution] nvidia_rtx failed (%s); falling back to spandrel.", e)
                spandrel_model = fallback_model
        else:
            spandrel_model = _select_spandrel_model(mode, model_name, denoise_model, deblur_model, upscale_model)
            if spandrel_model is None:
                raise ValueError(
                    "[Super Resolution] No Spandrel model selected. Pick model_name (or denoise_model/deblur_model) "
                    "from models/upscale_models, or wire an upscale_model."
                )

        model_scale = float(getattr(spandrel_model, "scale", 1.0) or 1.0)
        ow, oh = _target_size(w, h, same, scale, megapixels, max_scale=max(4.0, model_scale))
        platform = "AMD ROCm" if _is_rocm() else device.type
        logging.info("[Super Resolution] backend=spandrel (%s) mode=%s %dx%d->%dx%d", platform, mode, w, h, ow, oh)
        out = _run_spandrel(
            image,
            spandrel_model,
            ow,
            oh,
            strength,
            precision,
            batch_size,
            tile_size,
            tile_overlap,
            resize_method,
        )
        return io.NodeOutput(out, _resize_mask(mask, b, ow, oh), int(ow), int(oh))


class SuperResolutionExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [SuperResolutionAuto]


async def comfy_entrypoint() -> SuperResolutionExtension:
    return SuperResolutionExtension()
