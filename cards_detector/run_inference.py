#!/usr/bin/env python3
"""Simple inference helper for card_seg_exp3

Usage examples:
python run_inference.py --model best.pt --source inputtest/1.png --save
python run_inference.py --model best.pt --source images/ --save
"""
import argparse
from ultralytics import YOLO
from pathlib import Path


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument('--model', type=str, default='best.pt', help='Path to model weights')
    p.add_argument('--source', type=str, default='images/', help='Image or folder')
    p.add_argument('--output', type=str, default='runs/inference', help='Output project folder')
    p.add_argument('--imgsz', type=int, default=1024, help='Inference image size')
    p.add_argument('--conf', type=float, default=0.25, help='Confidence threshold')
    p.add_argument('--save', action='store_true', help='Save annotated output images')
    return p.parse_args()


def main():
    args = parse_args()
    model_path = Path(args.model)
    if not model_path.exists():
        raise FileNotFoundError(f"Model not found: {model_path}. Copy your best.pt into this folder or pass full path.")

    model = YOLO(str(model_path))

    # Run prediction
    model.predict(
        source=str(args.source),
        imgsz=args.imgsz,
        conf=args.conf,
        save=args.save,
        project=str(args.output),
        name='card_seg_results'
    )


if __name__ == '__main__':
    main()
