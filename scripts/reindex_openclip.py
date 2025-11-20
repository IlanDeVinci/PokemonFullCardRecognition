#!/usr/bin/env python3
"""Re-index card images using a stronger OpenCLIP model and FAISS HNSW.

Usage (PowerShell):
python scripts/reindex_openclip.py --images card_images_jpg --out_index data/index_vitl14.faiss --out_ids data/ids_vitl14.npy --model ViT-L-14

This script:
- Walks `--images` recursively to collect image files
- Computes image embeddings using OpenCLIP (default `ViT-L-14`)
- L2-normalizes embeddings and builds a FAISS HNSW index (inner-product search)
- Saves the FAISS index and the id->path mapping

Notes:
- Requires `open-clip-torch`, `faiss-cpu`, `torch`, `Pillow`, `tqdm` (these are listed in `requirements.txt`).
"""
from pathlib import Path
import argparse
import os
import sys
import math
import numpy as np
from PIL import Image
import torch
import open_clip
import faiss
from tqdm import tqdm


def find_images(root, exts=(".jpg", ".jpeg", ".png", ".webp")):
    root = Path(root)
    files = [str(p) for p in root.rglob("*") if p.suffix.lower() in exts]
    files.sort()
    return files


def batch(iterable, n=64):
    for i in range(0, len(iterable), n):
        yield iterable[i:i + n]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--images", default="card_images_jpg", help="Root folder with card images")
    p.add_argument("--out_index", default="data/index_vitl14.faiss", help="Output FAISS index path")
    p.add_argument("--out_ids", default="data/ids_vitl14.npy", help="Output ids (npy) mapping")
    p.add_argument("--model", default="ViT-L-14", help="OpenCLIP model name (image encoder) to use")
    p.add_argument("--pretrained", default="laion2b_s13b_b90k", help="OpenCLIP pretrained weights to use")
    p.add_argument("--batch_size", type=int, default=64)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--hnsw_m", type=int, default=64, help="HNSW M parameter (connectivity). Larger => higher accuracy & memory")
    p.add_argument("--ef_construction", type=int, default=200, help="HNSW efConstruction parameter for build time")
    p.add_argument("--ef_search", type=int, default=200, help="Recommended efSearch to use at query time (will be stored in index if possible)")
    args = p.parse_args()

    image_root = Path(args.images)
    if not image_root.exists():
        print(f"Images folder not found: {image_root}")
        sys.exit(1)

    files = find_images(image_root)
    if len(files) == 0:
        print("No images found under", image_root)
        sys.exit(1)

    print(f"Found {len(files)} images. Loading model {args.model} ({args.pretrained}) on {args.device} ...")
    # Validate requested device vs installed PyTorch build
    requested_device = args.device
    if requested_device.startswith('cuda') and not torch.cuda.is_available():
        print("Warning: requested --device cuda but PyTorch was not built with CUDA support.")
        print("Falling back to CPU. To use CUDA, install a CUDA-enabled PyTorch build matching your GPU/driver.")
        requested_device = 'cpu'
    device = torch.device(requested_device)
    # Try requested pretrained tag, fallback to some known tags if unavailable
    tried = []
    model = None
    preprocess = None
    candidates = [args.pretrained]
    # common fallback tags known to be available in many open-clip builds
    fallback_tags = ['laion400m_e31', 'laion400m_e32', 'laion2b_s32b_b82k', 'openai']
    for t in fallback_tags:
        if t not in candidates:
            candidates.append(t)

    for tag in candidates:
        if tag is None:
            continue
        try:
            model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=tag)
            print(f"Loaded model with pretrained tag: {tag}")
            break
        except Exception as exc:
            tried.append((tag, str(exc)))

    if model is None or preprocess is None:
        print("Failed to load any of the pretrained tags. Tried:")
        for tag, err in tried:
            print(f"- {tag}: {err}")
        print("Please run again with a valid --pretrained tag from your open-clip installation. Examples: laion400m_e31, laion400m_e32, laion2b_s32b_b82k, openai")
        sys.exit(1)

    model.to(device)
    model.eval()

    embed_list = []
    paths = []

    bs = int(args.batch_size)
    for chunk in tqdm(list(batch(files, bs)), desc="Embedding batches"):
        imgs = []
        for pth in chunk:
            try:
                img = Image.open(pth).convert('RGB')
            except Exception:
                # skip unreadable
                img = None
            imgs.append(img)
            paths.append(pth)

        # preprocess; create tensor batch while handling any None
        tensors = []
        valid_idx = []
        for i, im in enumerate(imgs):
            if im is None:
                continue
            tensors.append(preprocess(im))
            valid_idx.append(i)

        if len(tensors) == 0:
            continue

        batch_tensor = torch.stack(tensors, dim=0).to(device)

        with torch.no_grad():
            emb = model.encode_image(batch_tensor)
            emb = emb.detach().cpu().numpy().astype('float32')

        # L2 normalize
        faiss.normalize_L2(emb)
        # append in the same order as `paths` for those valid images
        embed_list.append(emb)

    # Concatenate embeddings
    embeddings = np.vstack(embed_list).astype('float32')
    assert embeddings.shape[0] == len(paths), f"Embeddings count {embeddings.shape[0]} != files {len(paths)}"

    d = embeddings.shape[1]
    print(f"Building FAISS HNSW index (d={d}) with M={args.hnsw_m} efConstruction={args.ef_construction} ...")

    # Use inner-product on normalized vectors => cosine similarity
    index = faiss.IndexHNSWFlat(d, int(args.hnsw_m))
    # set efConstruction if available
    try:
        index.hnsw.efConstruction = int(args.ef_construction)
    except Exception:
        pass

    index.add(embeddings)

    # store recommended efSearch in a metadata attribute if possible
    try:
        index.hnsw.efSearch = int(args.ef_search)
    except Exception:
        pass

    out_idx = Path(args.out_index)
    out_idx.parent.mkdir(parents=True, exist_ok=True)
    faiss.write_index(index, str(out_idx))

    out_ids = Path(args.out_ids)
    out_ids.parent.mkdir(parents=True, exist_ok=True)
    np.save(str(out_ids), np.array(paths, dtype=object))

    print(f"Saved index -> {out_idx}")
    print(f"Saved ids -> {out_ids}")


if __name__ == '__main__':
    main()
