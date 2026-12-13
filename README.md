# ComfyUI Super Resolution (Auto RTX / ROCm) ⚡

Single cross-platform ComfyUI custom node pack that auto-detects the GPU backend so workflows run unchanged on both **Windows/Linux NVIDIA RTX** and **AMD ROCm** machines.

## Node

- **Super Resolution (Auto RTX / ROCm) ⚡** (`SuperResolutionAuto`, category `image/upscaling`)
- Outputs match `LC RTX Super Resolution ⚡` 1-to-1: `(image, mask, width, height)`.
- Modes: `upscale`, `upscale (clean source)`, `denoise`, `deblur`.

### Auto-Detection (`backend = auto`)
1. **NVIDIA RTX** (`device.type == "cuda"`, `torch.version.hip` unset, and `nvidia-vfx` installed): runs `nvvfx.VideoSuperRes` with `rtx_quality` (`LOW`–`ULTRA`). If runtime initialization fails (e.g. non-RTX GPU) and a Spandrel model is configured, automatically falls back to Spandrel.
2. **AMD ROCm / non-RTX / CPU**: runs fast batched FP16/BF16 Spandrel inference with full-frame execution and automatic OOM fallback (`batch_size` halving → tiling).

You can also force `nvidia_rtx` or `spandrel` explicitly via the `backend` dropdown.

## Installation

### Option 1: Git Clone (Linux / Windows)
```bash
cd ComfyUI/custom_nodes
git clone https://github.com/Just-a-Star616/comfyui-super-res.git
```

### Option 2: Copy Folder
Copy the `comfyui-super-res` folder directly into `ComfyUI/custom_nodes/` and restart ComfyUI.

### Optional NVIDIA RTX Backend (`nvidia-vfx`)
On a Windows/Linux NVIDIA RTX machine, install `nvidia-vfx` into ComfyUI's Python environment (skip on AMD):
```bash
# Windows portable:
python_embeded\python.exe -m pip install nvidia-vfx

# Standard venv:
python -m pip install nvidia-vfx
```

## Recommended Spandrel Models (`ComfyUI/models/upscale_models/`)

- **Upscale (`model_name`)**: `2xNomosUni_span_multijpg`, `2xOpenProteus_Compact`, `2x_RealPLKSR`, or `4x-ClearRealityV1`
- **Denoise (`denoise_model`)**: `1xDeNoise_realplksr_otf` or `1xDeH264_realplksr`
- **Deblur (`deblur_model`)**: `NAFNet-GoPro-width64` (motion blur) or `1x-Focus` (general blur)
