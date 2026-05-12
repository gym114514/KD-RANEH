#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/miniforge3/bin:$PATH"
eval "$($HOME/miniforge3/bin/conda shell.bash hook)"
conda activate kd-raneh

python -m pip install --force-reinstall --no-cache-dir \
  torch torchvision \
  nvidia-cuda-runtime-cu12 \
  nvidia-cuda-cupti-cu12 \
  nvidia-cuda-nvrtc-cu12 \
  nvidia-cublas-cu12 \
  nvidia-cufft-cu12 \
  nvidia-cusolver-cu12 \
  nvidia-cusparse-cu12 \
  nvidia-cudnn-cu12 \
  nvidia-cufile-cu12 \
  nvidia-curand-cu12 \
  nvidia-cusparselt-cu12 \
  nvidia-nccl-cu12 \
  nvidia-nvjitlink-cu12 \
  nvidia-nvshmem-cu12

python - <<'PY'
import importlib.util
import torch
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('clip_spec', importlib.util.find_spec('clip') is not None)
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
PY
