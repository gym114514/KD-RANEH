#!/usr/bin/env bash
set -euo pipefail

show_sizes() {
  echo '--- sizes ---'
  du -sh "$HOME/.cache" 2>/dev/null || true
  du -sh "$HOME/.conda" 2>/dev/null || true
  du -sh "$HOME/miniforge3/pkgs" 2>/dev/null || true
  du -sh "$HOME/.local/share/Trash" 2>/dev/null || true
  python3 -m pip cache info 2>/dev/null || true
}

show_sizes

echo '--- cleaning ---'
rm -rf "$HOME/.cache/pip" 2>/dev/null || true
rm -rf "$HOME/.cache"/pip 2>/dev/null || true
rm -rf "$HOME/.cache/torch" 2>/dev/null || true
rm -rf "$HOME/.cache/huggingface" 2>/dev/null || true
rm -rf "$HOME/.cache/matplotlib" 2>/dev/null || true
rm -rf "$HOME/.cache/pytest" 2>/dev/null || true
rm -rf "$HOME/.cache/fontconfig" 2>/dev/null || true
rm -rf "$HOME/.local/share/Trash" 2>/dev/null || true

if [ -d "$HOME/miniforge3" ]; then
  export PATH="$HOME/miniforge3/bin:$PATH"
  eval "$("$HOME/miniforge3/bin/conda" shell.bash hook)"
  conda clean -a -y || true
fi

rm -rf "$HOME/miniforge3/pkgs" 2>/dev/null || true
show_sizes
