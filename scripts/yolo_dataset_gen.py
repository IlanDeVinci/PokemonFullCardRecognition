"""
Simple synthetic multi-card dataset generator.

It pastes random card images onto plain backgrounds with random scale/rotation/placement
and emits a minimal COCO-like JSON with bounding boxes (x,y,w,h) and image files.

Usage:
python scripts\yolo_dataset_gen.py --refs-dir card_images_jpg --out-dir dataset_synth --count 500
"""
import argparse
from pathlib import Path
import random
from PIL import Image
import json
import numpy as np


def paste_cards(refs_dir, out_dir, count=200, canvas_size=(1600, 1200), max_cards=4, backgrounds_dir=None):
    refs = list(Path(refs_dir).rglob("*.jpg"))
    bgs = []
    if backgrounds_dir:
        bgs = list(Path(backgrounds_dir).rglob("*.jpg"))
    out_dir = Path(out_dir)
    images_dir = out_dir / "images"
    labels_dir = out_dir / "labels"
    images_dir.mkdir(parents=True, exist_ok=True)
    labels_dir.mkdir(parents=True, exist_ok=True)

    annotations = {"images": [], "annotations": []}
    ann_id = 1
    for i in range(count):
        # choose background (or white if none)
        if bgs:
            bg_p = random.choice(bgs)
            bg = Image.open(bg_p).convert('RGB')
            bg = bg.resize(canvas_size, Image.LANCZOS)
            canvas = bg.copy()
        else:
            canvas = Image.new('RGB', canvas_size, (255, 255, 255))

        n_cards = random.randint(1, max_cards)
        boxes = []
        for j in range(n_cards):
            card_p = random.choice(refs)
            card = Image.open(card_p).convert('RGBA')
            # random scale and slight aspect jitter
            scale = random.uniform(0.25, 0.9)
            new_w = max(10, int(card.width * scale))
            new_h = max(10, int(card.height * scale))
            card = card.resize((new_w, new_h), Image.LANCZOS)
            angle = random.uniform(-20, 20)
            card = card.rotate(angle, expand=True)
            # random placement, allow partial overlap
            max_x = canvas_size[0] - card.width
            max_y = canvas_size[1] - card.height
            if max_x <= 0:
                x = 0
            else:
                x = random.randint(0, max_x)
            if max_y <= 0:
                y = 0
            else:
                y = random.randint(0, max_y)
            canvas.paste(card, (x, y), card)
            boxes.append((x, y, card.width, card.height, str(card_p)))

        img_name = f"synth_{i:05d}.jpg"
        images_dir.joinpath(img_name).parent.mkdir(parents=True, exist_ok=True)
        canvas.save(images_dir / img_name, quality=90)

        # write YOLO txt labels (one line per object): class cx cy w h (normalized)
        w_img, h_img = canvas_size
        label_lines = []
        for b in boxes:
            x, y, bw, bh, src = b
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            cx_n = cx / w_img
            cy_n = cy / h_img
            bw_n = bw / w_img
            bh_n = bh / h_img
            label_lines.append(f"0 {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")
        with open(labels_dir / (Path(img_name).stem + '.txt'), 'w', encoding='utf8') as f:
            f.write('\n'.join(label_lines))

        img_entry = {"id": i + 1, "file_name": img_name, "width": canvas_size[0], "height": canvas_size[1]}
        annotations["images"].append(img_entry)
        for b in boxes:
            x, y, w, h, src = b
            annotations["annotations"].append({
                "id": ann_id,
                "image_id": i + 1,
                "category_id": 1,
                "bbox": [x, y, w, h],
                "area": w * h,
                "iscrowd": 0,
                "src": src,
            })
            ann_id += 1

    with open(out_dir / "annotations.json", "w", encoding="utf8") as f:
        json.dump(annotations, f, indent=2)
    print(f"Wrote {count} images + annotations to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--canvas-w", type=int, default=1600, help='canvas width in pixels')
    p.add_argument("--canvas-h", type=int, default=1200, help='canvas height in pixels')
    p.add_argument("--max-cards", type=int, default=4, help='maximum number of cards per image')
    p.add_argument("--backgrounds-dir", default=None, help='folder with background images to use')
    args = p.parse_args()
    canvas_size = (args.canvas_w, args.canvas_h)
    paste_cards(args.refs_dir, args.out_dir, count=args.count, canvas_size=canvas_size, max_cards=args.max_cards, backgrounds_dir=args.backgrounds_dir)


if __name__ == "__main__":
    main()
