#!/usr/bin/env python3
"""Prepare MIRFlickr-25K dataset (download/extract/generate annotations)

Usage:
  python scripts/prepare_mirflickr.py --data_root data --out_dir mirflickr --attempt_download

The script will try a few known URLs to download an archive. If automatic
download fails it will instruct the user to manually place the images under
`<data_root>/<out_dir>/images` and will still generate train/val annotations
from existing images.
"""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import zipfile
import tarfile

from tqdm import tqdm

try:
    import requests
except Exception:  # pragma: no cover - runtime fallback
    requests = None


def try_download(url: str, dst: str, timeout: int = 30) -> bool:
    if requests is None:
        print("requests not available, skipping download attempts")
        return False

    try:
        resp = requests.get(url, stream=True, timeout=timeout)
        resp.raise_for_status()
        total = int(resp.headers.get("content-length", 0))
        with open(dst, "wb") as f, tqdm(total=total, unit="B", unit_scale=True, desc=os.path.basename(dst)) as pbar:
            for chunk in resp.iter_content(chunk_size=1024 * 1024):
                if chunk:
                    f.write(chunk)
                    pbar.update(len(chunk))
        return True
    except Exception as e:
        print(f"Download failed for {url}: {e}")
        if os.path.exists(dst):
            try:
                os.remove(dst)
            except Exception:
                pass
        return False


def extract_archive(archive_path: str, out_dir: str) -> bool:
    try:
        if zipfile.is_zipfile(archive_path):
            with zipfile.ZipFile(archive_path, 'r') as z:
                z.extractall(out_dir)
            return True
        if tarfile.is_tarfile(archive_path):
            with tarfile.open(archive_path, 'r:*') as t:
                t.extractall(out_dir)
            return True
        print("Unknown archive format:", archive_path)
        return False
    except Exception as e:
        print("Extraction failed:", e)
        return False


def generate_annotations(images_dir: str, out_json_train: str, out_json_val: str, split_ratio: float = 0.9, num_samples: int | None = None) -> None:
    images = [f for f in os.listdir(images_dir) if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
    images.sort()
    if num_samples:
        images = images[:num_samples]
    random.shuffle(images)
    split_index = int(len(images) * split_ratio)
    train_list = images[:split_index]
    val_list = images[split_index:]

    def build_list(img_list: list, start_id: int = 0) -> list:
        arr = []
        for i, fname in enumerate(img_list):
            base = os.path.splitext(fname)[0]
            text = base.replace('_', ' ').replace('-', ' ')
            # simple heuristic labels derived from filename words
            labels = [w for w in text.split() if len(w) > 1][:6]
            arr.append({'image_path': fname, 'text': text, 'labels': labels, 'image_id': start_id + i})
        return arr

    train_data = build_list(train_list, 0)
    val_data = build_list(val_list, len(train_list))

    with open(out_json_train, 'w', encoding='utf-8') as f:
        json.dump(train_data, f, ensure_ascii=False, indent=2)
    with open(out_json_val, 'w', encoding='utf-8') as f:
        json.dump(val_data, f, ensure_ascii=False, indent=2)

    print(f"Created {len(train_data)} train and {len(val_data)} val annotations at:\n  {out_json_train}\n  {out_json_val}")


def main() -> None:
    parser = argparse.ArgumentParser(description='Prepare MIRFlickr subset for KD-RANEH demo')
    parser.add_argument('--data_root', type=str, default='data', help='Root data folder')
    parser.add_argument('--out_dir', type=str, default='mirflickr', help='Output dataset folder under data_root')
    parser.add_argument('--num_samples', type=int, default=None, help='Limit number of images to use')
    parser.add_argument('--split_ratio', type=float, default=0.9, help='Train/val split ratio')
    parser.add_argument('--attempt_download', action='store_true', help='Try automatic download from known hosts')
    args = parser.parse_args()

    dest_root = os.path.join(args.data_root, args.out_dir)
    images_dir = os.path.join(dest_root, 'images')
    os.makedirs(images_dir, exist_ok=True)

    candidate_urls = [
        'https://press.liacs.nl/mirflickr/mirflickr.zip',
        'https://press.liacs.nl/mirflickr/mirflickr_25000.zip',
        'https://press.liacs.nl/mirflickr/MIRFLICKR-25K.zip',
        'https://press.liacs.nl/mirflickr/images.zip',
    ]

    if args.attempt_download:
        if requests is None:
            print('requests library not installed; install requests or run without --attempt_download')
        else:
            downloaded = False
            for url in candidate_urls:
                print('Trying', url)
                archive_path = os.path.join(dest_root, os.path.basename(url))
                ok = try_download(url, archive_path)
                if not ok:
                    continue
                if extract_archive(archive_path, dest_root):
                    downloaded = True
                    try:
                        os.remove(archive_path)
                    except Exception:
                        pass
                    break
            if not downloaded:
                print('Automatic download failed. Please visit https://press.liacs.nl/mirflickr/ and download the dataset manually.')
                print('Then extract images to', images_dir)
    else:
        print('Skipping automatic download. Ensure images are placed under', images_dir)

    # If images are located in a nested extracted folder, try to copy them
    if not any(fname.lower().endswith(('.jpg', '.jpeg', '.png')) for fname in os.listdir(images_dir)):
        for root, _, files in os.walk(dest_root):
            if root == images_dir:
                continue
            imgs = [f for f in files if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
            if imgs:
                print('Found images in', root, 'copying to', images_dir)
                for f in imgs:
                    src = os.path.join(root, f)
                    dst = os.path.join(images_dir, f)
                    if not os.path.exists(dst):
                        try:
                            shutil.copy2(src, dst)
                        except Exception:
                            pass
                break

    # Create annotations if we have images
    if any(fname.lower().endswith(('.jpg', '.jpeg', '.png')) for fname in os.listdir(images_dir)):
        train_json = os.path.join(dest_root, 'train_annotations.json')
        val_json = os.path.join(dest_root, 'val_annotations.json')
        generate_annotations(images_dir, train_json, val_json, split_ratio=args.split_ratio, num_samples=args.num_samples)
    else:
        print('No images found in', images_dir)
        print('Please download MIRFlickr-25K and extract image files under', images_dir)


if __name__ == '__main__':
    main()
