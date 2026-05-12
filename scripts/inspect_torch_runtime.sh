#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/miniforge3/bin:$PATH"
eval "$($HOME/miniforge3/bin/conda shell.bash hook)"
conda activate kd-raneh

echo '--- file ---'
ls -l "$HOME/miniforge3/envs/kd-raneh/lib/python3.11/site-packages/nvidia/cuda_runtime/lib/libcudart.so.12" || true

echo '--- pkg ---'
python -m pip show nvidia-cuda-runtime-cu12 torch torchvision clip || true
