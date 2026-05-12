#!/usr/bin/env python3
"""Move duplicate images (basenames already in images/) into a backup folder.

This script finds image files under `data/<dataset>` that are outside the
`data/<dataset>/images/` folder but share the same basename with files inside
`images/`. Those files are moved to `data/<dataset>/_moved_duplicates_backup/`.

Run from repository root:
  python scripts/cleanup_duplicates.py

"""
from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff', '.gif'}


def is_image_file(fname: str) -> bool:
    return Path(fname).suffix.lower() in IMAGE_EXTS


def main():
    dataset = Path('data') / 'mirflickr'
    if not dataset.exists():
        print('Dataset folder not found:', dataset)
        sys.exit(1)

    images_dir = dataset / 'images'
    if not images_dir.exists():
        print('Images folder not found under dataset:', images_dir)
        sys.exit(1)

    backup_dir = dataset / '_moved_duplicates_backup'
    backup_dir.mkdir(parents=True, exist_ok=True)

    moved = []
    skipped = []

    images_basenames = set(p.name for p in images_dir.iterdir() if p.is_file())

    for root, dirs, files in os.walk(dataset):
        rootp = Path(root)
        # skip the canonical images dir and the backup dir
        try:
            if rootp.resolve() == images_dir.resolve():
                continue
            if rootp.resolve() == backup_dir.resolve():
                continue
        except Exception:
            pass

        for fn in files:
            if not is_image_file(fn):
                continue
            src = rootp / fn
            # Only consider files outside images_dir
            try:
                if src.resolve().parent == images_dir.resolve():
                    continue
            except Exception:
                pass

            if fn in images_basenames:
                # move to backup preserving relative path
                rel = rootp.relative_to(dataset)
                target_dir = backup_dir / rel
                target_dir.mkdir(parents=True, exist_ok=True)
                dst = target_dir / fn
                try:
                    shutil.move(str(src), str(dst))
                    moved.append(str(src))
                except Exception as e:
                    print(f'Failed to move {src}: {e}')
            else:
                skipped.append(str(src))

    print(f'Total moved: {len(moved)}')
    if moved:
        print('Sample moved files:')
        for p in moved[:20]:
            print(' ', p)
    print(f'Total skipped (no matching basename in images/): {len(skipped)}')
    print('Backup folder:', backup_dir)


if __name__ == '__main__':
    main()
