#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/miniforge3/bin:$PATH"
eval "$($HOME/miniforge3/bin/conda shell.bash hook)"
conda activate kd-raneh

python -m pip install --force-reinstall --no-cache-dir --no-deps nvidia-cuda-runtime-cu12==12.8.90

python - <<'PY'
import os
from pathlib import Path
path = Path.home() / 'miniforge3/envs/kd-raneh/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12'
print('cudart_size', path.stat().st_size)
PY

python - <<'PY'
import torch
import importlib.util
print('torch', torch.__version__)
print('cuda_available', torch.cuda.is_available())
print('clip_spec', importlib.util.find_spec('clip') is not None)
if torch.cuda.is_available():
    print('device', torch.cuda.get_device_name(0))
PY
