"""
Compute OpenCLIP image embeddings for a folder of reference images and build a FAISS index.

Outputs written to `--out-dir`:
- `embeddings.npy` (N x D float32)
- `meta.json` (list of dicts {id, path})
- `faiss.index` (serialized index)

Usage (PowerShell):
python scripts\clip_faiss.py --refs-dir card_images_jpg --out-dir data_index --model ViT-B-32 --device cpu
"""
import argparse
import os
import json
from pathlib import Path
import numpy as np
from PIL import Image
import tqdm

import open_clip
import torch
import faiss


def iter_images(root):
    for p in Path(root).rglob("*.jpg"):
        yield p


def build_embeddings(refs_dir, out_dir, model_name="ViT-B-32", device="cuda"):
    # Prefer CUDA when requested and available, otherwise fallback to CPU.
    if isinstance(device, str) and device.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available — falling back to CPU")
        device = "cpu"
    device = torch.device(device)
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained="laion2b_s34b_b79k")
    model.to(device)
    model.eval()

    paths = list(iter_images(refs_dir))
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    embs = []
    meta = []
    with torch.no_grad():
        for p in tqdm.tqdm(paths, desc="Embedding images"):
            try:
                img = Image.open(p).convert('RGB')
                inp = preprocess(img).unsqueeze(0).to(device)
                emb = model.encode_image(inp)
                emb = emb.cpu().numpy()[0]
                norm = np.linalg.norm(emb)
                if norm > 0:
                    emb = emb / norm
                embs.append(emb.astype('float32'))
                meta.append({"id": str(len(meta)), "path": str(p.relative_to(Path.cwd()))})
            except Exception as e:
                print(f"Skipping {p}: {e}")

    embs = np.stack(embs, axis=0)
    np.save(out_dir / "embeddings.npy", embs)
    with open(out_dir / "meta.json", "w", encoding="utf8") as f:
        json.dump(meta, f, indent=2)

    d = embs.shape[1]
    try:
        index = faiss.IndexHNSWFlat(d, 32)
        index.hnsw.efConstruction = 200
        index.add(embs)
    except Exception:
        index = faiss.IndexFlatL2(d)
        index.add(embs)

    faiss.write_index(index, str(out_dir / "faiss.index"))
    print(f"Wrote embeddings ({embs.shape}) and index to {out_dir}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--refs-dir", required=True)
    p.add_argument("--out-dir", required=True)
    p.add_argument("--model", default="ViT-B-32")
    p.add_argument("--device", default="cuda")
    args = p.parse_args()
    build_embeddings(args.refs_dir, args.out_dir, model_name=args.model, device=args.device)


if __name__ == "__main__":
    main()
