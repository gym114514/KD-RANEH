#!/usr/bin/env python3
"""Generic dataset preparation script for KD-RANEH

Generates `train_annotations.json` and `val_annotations.json` under
`<data_root>/<out_dir>/` in the project's annotation format:

  [
    {
      "image_path": "im1001.jpg",   # relative filename placed under <out_dir>/images/
      "text": "generated or provided caption",
      "labels": ["dog", "outdoor"],
      "image_id": 1001
    },
    ...
  ]

Supported input modes:
 - tag_files: directory with text files named <label>.txt, each line an image id or filename
 - csv: CSV/TSV with columns `image_path`, optional `text`, optional `labels` (separator configurable)
 - image_based: no labels provided, annotations generated from filenames
 - coco: try to read COCO-style JSON (captions or instances)

The script will (by default) ensure images are available under `<data_root>/<out_dir>/images/`.
If images live elsewhere under the dataset folder, it can copy them into that folder unless
`--no_copy` is specified.

Examples
  python scripts/prepare_dataset.py --data_root data --out_dir mirflickr --label_mode tag_files --split_ratio 0.9

"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from typing import Dict, List, Optional, Set, Tuple


IMAGE_EXTS = {'.jpg', '.jpeg', '.png', '.bmp', '.tiff'}


def find_images(root: str) -> List[str]:
    """Recursively find image files under root. Return basenames."""
    images = []
    for dirpath, _, filenames in os.walk(root):
        for fn in filenames:
            if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                images.append(fn)
    images.sort()
    return images


def read_tag_files(label_dir: str, images_set: Set[str]) -> Dict[str, Set[str]]:
    """Parse label files in label_dir. Each file name (without ext) is a label; lines list image ids/filenames."""
    mapping: Dict[str, Set[str]] = {}
    for fn in os.listdir(label_dir):
        path = os.path.join(label_dir, fn)
        if not os.path.isfile(path):
            continue
        name, ext = os.path.splitext(fn)
        if ext.lower() != '.txt':
            continue
        if name.lower() in {'readme', 'owner_ids', 'common_tags'}:
            continue

        label = name
        with open(path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                token = line.strip()
                if not token:
                    continue

                # Normalize token: if it contains image ext, take basename
                tbase = os.path.basename(token)
                cand = None

                if os.path.splitext(tbase)[1].lower() in IMAGE_EXTS:
                    # token looks like a filename
                    if tbase in images_set:
                        cand = tbase
                    else:
                        # try to find matching file that endswith tbase
                        for im in images_set:
                            if im.endswith(tbase):
                                cand = im
                                break
                else:
                    # token may be numeric id; try common filename patterns
                    if token.isdigit():
                        patterns = [f"im{token}.jpg", f"im{int(token):05d}.jpg", f"{token}.jpg"]
                        for p in patterns:
                            if p in images_set:
                                cand = p
                                break

                    # fallback: pick first image that contains token substring
                    if cand is None:
                        for im in images_set:
                            if token in im:
                                cand = im
                                break

                if cand is not None:
                    mapping.setdefault(cand, set()).add(label)

    return mapping


def read_csv_annotations(csv_path: str, images_set: Set[str], labels_sep: str = '|') -> Dict[str, Dict]:
    import csv

    mapping = {}
    with open(csv_path, 'r', encoding='utf-8', errors='ignore') as f:
        dialect = csv.Sniffer().sniff(f.read(4096))
        f.seek(0)
        reader = csv.DictReader(f, dialect=dialect)
        for row in reader:
            image_path = row.get('image_path') or row.get('filename') or row.get('image')
            if not image_path:
                continue
            fname = os.path.basename(image_path)
            if fname not in images_set:
                # try to find matching
                candidates = [im for im in images_set if im.endswith(fname) or fname in im]
                if candidates:
                    fname = candidates[0]
                else:
                    continue

            text = row.get('text') or row.get('caption') or ''
            labels_raw = row.get('labels') or row.get('tags') or ''
            labels = [l.strip() for l in re_split_labels(labels_raw, labels_sep) if l.strip()]

            mapping[fname] = {
                'text': text,
                'labels': labels
            }

    return mapping


def re_split_labels(s: str, sep: str) -> List[str]:
    if not s:
        return []
    if sep in s:
        return s.split(sep)
    if ',' in s:
        return s.split(',')
    return [s]


def read_coco_annotations(coco_json: str, images_set: Set[str]) -> Dict[str, Dict]:
    # Try to parse COCO captions or annotations without pycocotools
    with open(coco_json, 'r', encoding='utf-8') as f:
        coco = json.load(f)

    images_info = {img['id']: img for img in coco.get('images', [])}
    mapping: Dict[str, Dict] = {}

    # captions
    if 'annotations' in coco and coco['annotations']:
        ann_by_img = {}
        for ann in coco['annotations']:
            img_id = ann.get('image_id') or ann.get('image')
            if img_id is None:
                continue
            ann_by_img.setdefault(img_id, []).append(ann)

        for img_id, anns in ann_by_img.items():
            info = images_info.get(img_id)
            if not info:
                continue
            fname = os.path.basename(info.get('file_name', ''))
            if fname not in images_set:
                # try matching
                candidates = [im for im in images_set if im.endswith(fname) or fname in im]
                if candidates:
                    fname = candidates[0]
                else:
                    continue

            # for captions annotations, collect captions
            captions = [a.get('caption') or '' for a in anns if 'caption' in a or 'caption' in a]
            text = ' '.join([c for c in captions if c])[:200]
            mapping[fname] = {'text': text, 'labels': []}

    return mapping


def ensure_images_folder(dest_root: str, images_found: List[str], no_copy: bool = False) -> str:
    """Ensure images live under dest_root/images/. Copy if necessary (unless no_copy). Return images folder path."""
    images_dir = os.path.join(dest_root, 'images')
    os.makedirs(images_dir, exist_ok=True)

    # Check if images already in images_dir
    imgs_in_images_dir = find_images(images_dir)
    if imgs_in_images_dir:
        return images_dir

    # Otherwise try to find images under dest_root itself and copy
    candidates = []
    for fn in images_found:
        src = os.path.join(dest_root, fn)
        if os.path.exists(src):
            candidates.append(fn)

    if not candidates:
        # search recursively and copy found images
        for dirpath, _, filenames in os.walk(dest_root):
            if os.path.abspath(dirpath) == os.path.abspath(images_dir):
                continue
            for fn in filenames:
                if os.path.splitext(fn)[1].lower() in IMAGE_EXTS:
                    src = os.path.join(dirpath, fn)
                    dst = os.path.join(images_dir, fn)
                    if not os.path.exists(dst) and not no_copy:
                        try:
                            shutil.copy2(src, dst)
                        except Exception:
                            pass
    else:
        for fn in candidates:
            src = os.path.join(dest_root, fn)
            dst = os.path.join(images_dir, fn)
            if not os.path.exists(dst) and not no_copy:
                try:
                    shutil.copy2(src, dst)
                except Exception:
                    pass

    return images_dir


def build_annotations(dest_root: str, images_dir: str, labels_map: Dict[str, Set[str]], extra_meta: Dict[str, Dict]) -> List[Dict]:
    """Construct annotation records for all images under images_dir."""
    images = find_images(images_dir)
    records = []
    for i, fname in enumerate(images):
        labels = sorted(list(labels_map.get(fname, set()))) if labels_map else []
        meta = extra_meta.get(fname, {}) if extra_meta else {}
        text = meta.get('text') or os.path.splitext(fname)[0].replace('_', ' ')
        image_id = meta.get('image_id') or extract_numeric_id(fname) or i

        records.append({
            'image_path': fname,
            'text': text,
            'labels': labels,
            'image_id': int(image_id)
        })

    return records


def extract_numeric_id(fname: str) -> Optional[int]:
    base = os.path.splitext(fname)[0]
    digits = ''.join([c for c in base if c.isdigit()])
    if digits:
        try:
            return int(digits)
        except Exception:
            return None
    return None


def save_splits(records: List[Dict], out_dir: str, split_ratio: float, seed: int, num_samples: Optional[int]):
    random.seed(seed)
    if num_samples is not None and num_samples < len(records):
        records = random.sample(records, num_samples)
    random.shuffle(records)
    split_idx = int(len(records) * split_ratio)
    train = records[:split_idx]
    val = records[split_idx:]

    train_path = os.path.join(out_dir, 'train_annotations.json')
    val_path = os.path.join(out_dir, 'val_annotations.json')

    with open(train_path, 'w', encoding='utf-8') as f:
        json.dump(train, f, ensure_ascii=False, indent=2)
    with open(val_path, 'w', encoding='utf-8') as f:
        json.dump(val, f, ensure_ascii=False, indent=2)

    print(f"Created {len(train)} train and {len(val)} val annotations at:\n  {train_path}\n  {val_path}")


def parse_args():
    parser = argparse.ArgumentParser(description='Prepare dataset for KD-RANEH')
    parser.add_argument('--data_root', type=str, default='data')
    parser.add_argument('--out_dir', type=str, required=True,
                        help='Dataset folder under data_root, e.g. mirflickr')
    parser.add_argument('--label_mode', type=str, choices=['tag_files', 'csv', 'image_based', 'coco'],
                        default='tag_files')
    parser.add_argument('--label_dir', type=str, default=None,
                        help='Directory containing label files (for tag_files mode). Defaults to dataset root')
    parser.add_argument('--csv_file', type=str, default=None, help='CSV/TSV annotations file')
    parser.add_argument('--coco_json', type=str, default=None, help='COCO annotations JSON path')
    parser.add_argument('--split_ratio', type=float, default=0.9)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--num_samples', type=int, default=None)
    parser.add_argument('--no_copy', action='store_true', help='Do not copy images into images/ folder')
    return parser.parse_args()


def main():
    args = parse_args()
    dest_root = os.path.join(args.data_root, args.out_dir)
    if not os.path.exists(dest_root):
        print('Dataset folder not found:', dest_root)
        sys.exit(1)

    # images may live under dest_root or dest_root/images
    images_dir_candidate = os.path.join(dest_root, 'images')
    images = find_images(images_dir_candidate) if os.path.exists(images_dir_candidate) else []
    if not images:
        # try top-level
        images = find_images(dest_root)

    images_set = set(images)

    # Ensure images are under dest_root/images
    images_dir = ensure_images_folder(dest_root, images, no_copy=args.no_copy)
    images = find_images(images_dir)
    images_set = set(images)

    labels_map: Dict[str, Set[str]] = {}
    extra_meta: Dict[str, Dict] = {}

    if args.label_mode == 'tag_files':
        label_dir = args.label_dir or dest_root
        labels_map = read_tag_files(label_dir, images_set)
    elif args.label_mode == 'csv':
        if not args.csv_file:
            print('csv mode requires --csv_file')
            sys.exit(1)
        extra_meta = read_csv_annotations(args.csv_file, images_set)
    elif args.label_mode == 'coco':
        coco_json = args.coco_json or os.path.join(dest_root, 'annotations.json')
        if not os.path.exists(coco_json):
            print('COCO json not found:', coco_json)
            sys.exit(1)
        extra_meta = read_coco_annotations(coco_json, images_set)
    else:
        # image_based: leave labels empty
        labels_map = {}

    # merge extra_meta labels into labels_map
    for fname, meta in extra_meta.items():
        if 'labels' in meta and meta['labels']:
            labels_map.setdefault(fname, set()).update(meta['labels'])

    records = build_annotations(dest_root, images_dir, labels_map, extra_meta)
    save_splits(records, dest_root, args.split_ratio, args.seed, args.num_samples)


if __name__ == '__main__':
    main()
