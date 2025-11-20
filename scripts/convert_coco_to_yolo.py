# scripts/convert_coco_to_yolo.py
import json
from pathlib import Path
from PIL import Image

def convert(coco_json_path, images_dir, out_labels_dir, class_id_map=None):
    coco = json.load(open(coco_json_path, 'r', encoding='utf8'))
    images = {img['id']: img for img in coco.get('images', [])}
    annos = coco.get('annotations', [])

    out_labels_dir = Path(out_labels_dir)
    out_labels_dir.mkdir(parents=True, exist_ok=True)

    # default: only one class -> id 0
    if class_id_map is None:
        class_id_map = {1: 0}  # map original category_id 1 -> 0

    # group annotations by image_id
    from collections import defaultdict
    per_image = defaultdict(list)
    for a in annos:
        per_image[a['image_id']].append(a)

    for img_id, img_info in images.items():
        file_name = img_info['file_name']
        img_path = Path(images_dir) / file_name
        if not img_path.exists():
            print('Missing image:', img_path)
            continue
        w = img_info.get('width')
        h = img_info.get('height')
        # if not present, read image
        if w is None or h is None:
            with Image.open(img_path) as im:
                w, h = im.size

        lines = []
        for a in per_image.get(img_id, []):
            bbox = a['bbox']  # [x,y,w,h] in pixels
            x, y, bw, bh = bbox
            cx = x + bw / 2.0
            cy = y + bh / 2.0
            # normalize
            cx_n = cx / w
            cy_n = cy / h
            bw_n = bw / w
            bh_n = bh / h
            orig_cat = a.get('category_id', 1)
            cls = class_id_map.get(orig_cat, 0)
            lines.append(f"{cls} {cx_n:.6f} {cy_n:.6f} {bw_n:.6f} {bh_n:.6f}")

        # write label file (same stem as image)
        label_path = out_labels_dir / (Path(file_name).stem + '.txt')
        with open(label_path, 'w', encoding='utf8') as f:
            f.write('\n'.join(lines))

    print('Wrote labels to', out_labels_dir)

if __name__ == '__main__':
    import argparse
    p = argparse.ArgumentParser()
    p.add_argument('--coco', default='dataset_synth/annotations.json')
    p.add_argument('--images', default='dataset_synth/images')
    p.add_argument('--out', default='dataset_synth/labels')
    args = p.parse_args()
    convert(args.coco, args.images, args.out)