"""
Run Ultralytics YOLO (v11) detection on images and return 4-point quads for each detected card.

This module exposes `detect_quads_from_image` which can be imported by the pipeline.

Usage (CLI):
python scripts\yolo_extract_warp.py --weights path\to\best.pt --source some_photo.jpg --out-dir pipeline\crops --device cuda
"""
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO
from utils.image_utils import find_card_quads_by_contours


def expand_box(box, img_w, img_h, pad=0.1):
    # box: [x1, y1, x2, y2]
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


def detect_quads_from_image(image_path, weights_path, device='cuda', imgsz=1024, conf=0.25, save_crops_dir=None):
    """
    Returns list of quads (4x2 float32 arrays) for each detected object.
    If `save_crops_dir` is provided, writes perspective-corrected crops (625x800).
    """
    model = YOLO(str(weights_path))
    # predict on single image
    results = model.predict(source=str(image_path), imgsz=imgsz, conf=conf, device=device)
    quads = []
    img = cv2.imread(str(image_path))
    if img is None:
        return quads
    h, w = img.shape[:2]
    # results is a list (one per image). We process first
    res = results[0]
    # get boxes; ultralytics may store boxes in res.boxes.xyxy
    try:
        boxes = res.boxes.xyxy.cpu().numpy()
    except Exception:
        try:
            boxes = res.boxes.xyxy.numpy()
        except Exception:
            boxes = []

    for i, b in enumerate(boxes):
        x1, y1, x2, y2 = [float(x) for x in b]
        ex1, ey1, ex2, ey2 = expand_box((x1, y1, x2, y2), w, h, pad=0.12)
        crop = img[ey1:ey2, ex1:ex2]
        quad = None
        if crop.size != 0:
            gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            # find contours inside crop
            contours, _ = cv2.findContours(th, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            if contours:
                # pick largest
                c = max(contours, key=cv2.contourArea)
                peri = cv2.arcLength(c, True)
                approx = cv2.approxPolyDP(c, 0.02 * peri, True)
                if len(approx) >= 4:
                    # select 4 extreme points if more than 4
                    pts = approx.reshape(-1, 2)
                    if pts.shape[0] > 4:
                        rect = cv2.minAreaRect(c)
                        box = cv2.boxPoints(rect)
                        quad = box + np.array([ex1, ey1])
                    else:
                        quad = pts.astype('float32') + np.array([ex1, ey1])
        if quad is None:
            # fallback to axis-aligned box corners
            quad = box_to_quad((x1, y1, x2, y2))
        # ensure ordering is consistent (clockwise) will be handled by warp function
        quads.append(quad.astype('float32'))
        # optionally save crops
        if save_crops_dir is not None:
            from utils.image_utils import four_point_transform
            try:
                warped = four_point_transform(img, quad, w=625, h=800)
                outdir = Path(save_crops_dir)
                outdir.mkdir(parents=True, exist_ok=True)
                fname = Path(image_path).stem
                cv2.imwrite(str(outdir / f"{fname}_crop_{i:03d}.jpg"), warped)
            except Exception:
                pass

    return quads


if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--weights', required=True)
    p.add_argument('--source', required=True)
    p.add_argument('--out-dir', required=False)
    p.add_argument('--device', default='cuda')
    p.add_argument('--imgsz', type=int, default=1024)
    p.add_argument('--conf', type=float, default=0.25)
    args = p.parse_args()
    quads = detect_quads_from_image(args.source, args.weights, device=args.device, imgsz=args.imgsz, conf=args.conf, save_crops_dir=args.out_dir)
    print(f"Detected {len(quads)} objects")
