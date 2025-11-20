"""
Generate standardized reference images and augmentations for recognition training.

This script:
- Walks `--refs-root` for images (recursively)
- Creates `dataset/refs/{id}.jpg` resized to 625x800
- Creates `dataset/aug/{id}/aug_{:04d}.jpg` with augmentations (N per ref)
- Writes `dataset/metadata.csv` with columns: id,name,relpath,set

Usage:
python scripts\generate_ref_aug_dataset.py --refs-root card_images_jpg --out-dir dataset --augs-per 30 --workers 4
"""
import argparse
from pathlib import Path
from PIL import Image
import csv
import os
import random
from tqdm import tqdm
import albumentations as A
import numpy as np


def make_transform():
    # strong but reasonable set of augmentations for recognition
    return A.Compose([
        A.RandomResizedCrop(800, 625, scale=(0.9, 1.0), ratio=(0.75, 1.33), p=0.5),
        A.ShiftScaleRotate(shift_limit=0.06, scale_limit=0.08, rotate_limit=8, border_mode=0, p=0.6),
        A.RandomBrightnessContrast(brightness_limit=0.2, contrast_limit=0.2, p=0.5),
        A.OneOf([A.GaussNoise(var_limit=(5.0, 30.0)), A.GaussianBlur(blur_limit=(1, 3))], p=0.3),
        A.OneOf([A.MotionBlur(blur_limit=3), A.MedianBlur(blur_limit=3)], p=0.2),
        A.ColorJitter(brightness=0.15, contrast=0.15, saturation=0.15, hue=0.05, p=0.3),
        A.CLAHE(clip_limit=2.0, tile_grid_size=(8,8), p=0.15),
        A.RandomGamma(gamma_limit=(85,115), p=0.2),
        A.CoarseDropout(max_holes=8, max_height=40, max_width=40, p=0.15),
    ])


def save_image(img, p, img_format='JPEG', quality=95):
    p.parent.mkdir(parents=True, exist_ok=True)
    fmt = img_format.upper()
    # For WebP use format='WEBP'
    if fmt == 'WEBP':
        img.save(p.with_suffix('.webp'), format='WEBP', quality=quality)
    else:
        # default JPEG
        img.save(p, quality=quality, optimize=True)


def process_refs(refs_root, out_dir, augs_per=30, size=(625, 800), img_format='jpg', img_quality=90):
    refs = list(Path(refs_root).rglob('*.jpg'))
    refs += list(Path(refs_root).rglob('*.png'))
    refs = [p for p in refs if p.is_file()]
    out_dir = Path(out_dir)
    refs_out = out_dir / 'refs'
    aug_out = out_dir / 'aug'
    meta_csv = out_dir / 'metadata.csv'

    transform = make_transform()

    rows = []
    for idx, p in enumerate(tqdm(refs, desc='refs')):
        id_str = f'{idx:06d}'
        try:
            img = Image.open(p).convert('RGB')
        except Exception:
            continue
        # resize preserving aspect by letterbox/crop to exactly target size
        img = img.resize((size[0], size[1]), Image.LANCZOS) if img.size != (size[0], size[1]) else img
        ext = img_format.lower()
        if img_format.upper() == 'WEBP':
            ref_path = refs_out / f'{id_str}.webp'
        else:
            ref_path = refs_out / f'{id_str}.{ext}'
        save_image(img, ref_path, img_format, img_quality)

        # create augmentations
        aug_folder = aug_out / id_str
        for a in range(augs_per):
            arr = np.array(img)
            augmented = transform(image=arr)['image']
            im = Image.fromarray(augmented)
            # name with requested extension
            if img_format.upper() == 'WEBP':
                outp = aug_folder / f'aug_{a:04d}.webp'
            else:
                outp = aug_folder / f'aug_{a:04d}.{img_format.lower()}'
            save_image(im, outp, img_format, img_quality)

        # metadata: id, name, relpath, set (parent folder)
        name = p.stem
        rel = str(p)
        setname = str(p.parent.name)
        rows.append((id_str, name, rel, setname))

    # write metadata
    with open(meta_csv, 'w', newline='', encoding='utf8') as f:
        w = csv.writer(f)
        w.writerow(['id', 'name', 'path', 'set'])
        for r in rows:
            w.writerow(r)

    print('Wrote refs to', refs_out)
    print('Wrote augs to', aug_out)
    print('Wrote metadata to', meta_csv)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--refs-root', required=True)
    p.add_argument('--out-dir', default='dataset')
    p.add_argument('--augs-per', type=int, default=30)
    p.add_argument('--image-format', default='jpg', choices=['jpg','jpeg','webp'], help='output image format for refs and augs')
    p.add_argument('--image-quality', type=int, default=90, help='output image quality (1-100)')
    args = p.parse_args()
    process_refs(args.refs_root, args.out_dir, augs_per=args.augs_per, img_format=args.image_format, img_quality=args.image_quality)


if __name__ == '__main__':
    main()
