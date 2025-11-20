"""
Detect cards in images (by contours) and perspective-warp them to 625x800.

Usage:
python scripts\extract_warp.py --in-dir card_images_jpg --out-dir pipeline\crops
"""
import argparse
import cv2
import os
from pathlib import Path
import numpy as np
from utils.image_utils import find_card_quads_by_contours, four_point_transform


def process_image(path, out_dir, force=False):
    img = cv2.imread(str(path))
    if img is None:
        print(f"Cannot read {path}")
        return 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blur = cv2.GaussianBlur(gray, (5, 5), 0)
    _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    quads = find_card_quads_by_contours(th)
    saved = 0
    for i, q in enumerate(quads):
        try:
            warp = four_point_transform(img, q, w=625, h=800)
            subdir = out_dir / path.stem
            subdir.mkdir(parents=True, exist_ok=True)
            out_path = subdir / f"crop_{i:03d}.jpg"
            if not out_path.exists() or force:
                cv2.imwrite(str(out_path), warp)
                saved += 1
        except Exception as e:
            print(f"Failed warp for {path} quad {i}: {e}")
    # fallback: if no quads, try sliding window around center (optional)
    if saved == 0:
        h, w = img.shape[:2]
        cw, ch = 625, 800
        if w >= cw and h >= ch:
            x = (w - cw) // 2
            y = (h - ch) // 2
            crop = img[y:y+ch, x:x+cw]
            subdir = out_dir / path.stem
            subdir.mkdir(parents=True, exist_ok=True)
            out_path = subdir / f"crop_center.jpg"
            if not out_path.exists() or force:
                cv2.imwrite(str(out_path), crop)
                saved += 1
    return saved


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--force", action="store_true")
    args = p.parse_args()
    in_dir = Path(args.in_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    total = 0
    for pth in in_dir.rglob("*.jpg"):
        saved = process_image(pth, out_dir, force=args.force)
        if saved:
            print(f"Processed {pth}: saved {saved} crops")
        total += saved
    print(f"Total crops saved: {total}")


if __name__ == "__main__":
    main()
