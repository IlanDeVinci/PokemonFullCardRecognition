#!/usr/bin/env python3
"""Extract perspective-corrected card crops from model predictions.

This script runs the Ultralytics model on images (or uses existing predictions)
and for each detected card produces a warped crop (default 625x800) that is
rotated and perspective-corrected so the card appears straight and fully visible.

It prefers using segmentation polygons when available, and falls back to
contour detection inside an expanded box if masks aren't available.

Example:
python card_detector/extract_cards.py --model runs/segment/card_seg_exp3/weights/best.pt --source inputtest/1.png --outdir pipeline/crops --device cpu
"""
from pathlib import Path
import sys
import argparse
import cv2
import numpy as np
from ultralytics import YOLO

# Ensure repo root is on sys.path so sibling packages like `utils` can be imported
REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from utils.image_utils import four_point_transform, order_points_clockwise, correct_card_orientation
import json


def expand_box(box, img_w, img_h, pad=0.04):
    x1, y1, x2, y2 = box
    w = x2 - x1
    h = y2 - y1
    dx = w * pad
    dy = h * pad
    nx1 = max(0, int(x1 - dx))
    ny1 = max(0, int(y1 - dy))
    nx2 = min(img_w - 1, int(x2 + dx))
    ny2 = min(img_h - 1, int(y2 + dy))
    return nx1, ny1, nx2, ny2


def box_to_quad(box):
    x1, y1, x2, y2 = box
    return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], dtype='float32')


def poly_to_quad(poly, img_offset=(0, 0)):
    # poly: Nx2 ndarray or list of points. Try to approximate to 4 points.
    pts = np.array(poly, dtype='float32')
    if pts.shape[0] >= 4:
        # approximate polygon to reduce number of vertices
        peri = cv2.arcLength(pts, True) if pts.shape[0] > 1 else 0
        approx = cv2.approxPolyDP(pts, 0.02 * peri, True) if peri > 0 else pts
        if approx.shape[0] >= 4:
            if approx.shape[0] > 4:
                rect = cv2.minAreaRect(pts)
                box = cv2.boxPoints(rect)
                return (box + np.array(img_offset)).astype('float32')
            return (approx.reshape(-1, 2) + np.array(img_offset)).astype('float32')
    # fallback
    return None


def expand_quad(quad, pad_frac=-0.02):
    """Shrink or expand a quad from its centroid by pad_frac (fraction of size).
    Use negative pad_frac to shrink inward (removes background edges).
    quad: (4,2) array
    Returns modified quad as (4,2) float32
    """
    q = np.array(quad, dtype='float32')
    center = q.mean(axis=0)
    # compute scale based on spread (max distance from center)
    dists = np.linalg.norm(q - center, axis=1)
    if dists.max() == 0:
        return q
    scale = 1.0 + pad_frac  # negative pad_frac shrinks toward center
    new_q = center + (q - center) * scale
    return new_q.astype('float32')


def extract_crops_from_image(img_path, model, outdir, device='cpu', imgsz=1024, conf=0.25, crop_w=625, crop_h=800):
    results = model.predict(source=str(img_path), imgsz=imgsz, conf=conf, device=device)
    if len(results) == 0:
        return 0
    res = results[0]
    img = cv2.imread(str(img_path))
    if img is None:
        return 0
    h, w = img.shape[:2]
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)

    # get boxes
    try:
        boxes = res.boxes.xyxy.cpu().numpy()
    except Exception:
        try:
            boxes = res.boxes.xyxy.numpy()
        except Exception:
            boxes = []

    # try get segmentation polygons if available
    polys = None
    try:
        masks = getattr(res, 'masks', None)
        if masks is not None:
            # ultralytics exposes masks.xy as list of polygons (one per instance)
            polys = getattr(masks, 'xy', None) or getattr(masks, 'xyxy', None) or None
    except Exception:
        polys = None

    saved = 0
    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [float(x) for x in b]
        quad = None
        if polys is not None:
            try:
                poly = polys[i]  # list of [x,y] points
                quad = poly_to_quad(poly, img_offset=(0, 0))
            except Exception:
                quad = None

        if quad is None:
            # fallback: contour detection inside expanded box
            ex1, ey1, ex2, ey2 = expand_box((x1, y1, x2, y2), w, h, pad=0.04)
            crop = img[ey1:ey2, ex1:ex2]
            if crop.size == 0:
                quad = box_to_quad((x1, y1, x2, y2))
            else:
                gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
                blur = cv2.GaussianBlur(gray, (5, 5), 0)
                _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
                contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
                if contours:
                    c = max(contours, key=cv2.contourArea)
                    peri = cv2.arcLength(c, True)
                    approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                    if len(approx) >= 4:
                        pts = approx.reshape(-1, 2)
                        if pts.shape[0] > 4:
                            rect = cv2.minAreaRect(c)
                            box = cv2.boxPoints(rect)
                            quad = box + np.array([ex1, ey1])
                        else:
                            quad = pts.astype('float32') + np.array([ex1, ey1])
                if quad is None:
                    quad = box_to_quad((x1, y1, x2, y2))

        # ensure quad is float32 Nx2
        quad = np.array(quad, dtype='float32')
        # shrink quad slightly inward to avoid background edges in crop
        try:
            quad_shrunk = expand_quad(quad, pad_frac=-0.02)  # negative = shrink inward
            # ensure ordering is clockwise and form (4,2)
            quad_shrunk = order_points_clockwise(np.array(quad_shrunk, dtype='float32'))
            warped = four_point_transform(img, quad_shrunk, w=crop_w, h=crop_h)
            # Correct orientation using local heuristic (evaluate 4 rotations)
            try:
                warped = correct_card_orientation(warped)
            except Exception:
                pass
            stem = Path(img_path).stem
            out_path = outdir / f"{stem}_card_{i:03d}.jpg"
            cv2.imwrite(str(out_path), warped)
            # save quad coords for reference
            meta = {
                'source': str(img_path),
                'quad': quad_shrunk.tolist(),
                'box': [x1, y1, x2, y2]
            }
            with open(str(outdir / f"{stem}_card_{i:03d}.json"), 'w') as f:
                json.dump(meta, f, indent=2)
            saved += 1
        except Exception:
            # fallback to saving axis-aligned crop
            xi1, yi1, xi2, yi2 = int(x1), int(y1), int(x2), int(y2)
            crop = img[yi1:yi2, xi1:xi2]
            if crop.size != 0:
                stem = Path(img_path).stem
                out_path = outdir / f"{stem}_card_{i:03d}_ax.jpg"
                cv2.imwrite(str(out_path), crop)
                saved += 1

    return saved


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', required=True, help='Path to weights (.pt)')
    p.add_argument('--source', required=True, help='Image file or folder')
    p.add_argument('--outdir', default='pipeline/crops', help='Directory to write crops')
    p.add_argument('--device', default='cpu', help='Device (cpu or cuda)')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--conf', type=float, default=0.25)
    p.add_argument('--crop-w', type=int, default=625)
    p.add_argument('--crop-h', type=int, default=800)
    return p.parse_args()


def main():
    args = parse_args()
    model = YOLO(str(args.model))
    src = Path(args.source)
    files = []
    if src.is_dir():
        for ext in ('*.jpg', '*.png', '*.jpeg', '*.bmp'):
            files.extend(sorted(src.glob(ext)))
    else:
        files = [src]

    total = 0
    for f in files:
        saved = extract_crops_from_image(f, model, args.outdir, device=args.device, imgsz=args.imgsz, conf=args.conf, crop_w=args.crop_w, crop_h=args.crop_h)
        print(f"{f.name}: saved {saved} crops")
        total += saved

    print(f"Total crops saved: {total}")


if __name__ == '__main__':
    main()
