#!/usr/bin/env bash
set -euo pipefail

echo '--- sizes before ---'
du -sh "$HOME/miniforge3" || true
du -sh "$HOME/miniforge3/pkgs" || true
du -sh "$HOME/.cache" || true

echo 'running conda clean -a -y and rm -rf pip cache...'
if [ -f "$HOME/miniforge3/bin/conda" ]; then
  eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
  conda clean -a -y || true
fi
rm -rf "$HOME/miniforge3/pkgs" || true
rm -rf "$HOME/.cache/pip" || true

echo '--- sizes after ---'
du -sh "$HOME/miniforge3" || true
du -sh "$HOME/.cache" || true
