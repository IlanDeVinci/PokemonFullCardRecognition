#!/usr/bin/env python3
"""Query a FAISS index using an OpenCLIP image embedding.

Usage examples (PowerShell):
python query_with_faiss.py --image pipeline/crops/some_crop.jpg --index data/index.faiss --ids data/ids.npy --model ViT-B-32 --k 5

If your index was built with normalized vectors, pass --normalize (default True).
"""
import argparse
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
import open_clip
import faiss


def load_ids(ids_path):
    p = Path(ids_path)
    if not p.exists():
        return None
    if p.suffix.lower() in ('.npy', '.npz'):
        return np.load(str(p), allow_pickle=True)
    if p.suffix.lower() in ('.json',):
        with open(str(p), 'r', encoding='utf8') as f:
            return json.load(f)
    # fallback: try numpy
    try:
        return np.load(str(p), allow_pickle=True)
    except Exception:
        return None


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--image', required=True, help='Path to query image')
    p.add_argument('--index', default='data/index.faiss', help='Path to FAISS index')
    p.add_argument('--ids', default='data/ids.npy', help='Path to ids mapping (npy or json)')
    p.add_argument('--model', default='ViT-B-32', help='OpenCLIP model name used when building index')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--pretrained', default=None, help='Pretrained weights tag/path to load for the OpenCLIP model')
    p.add_argument('--k', type=int, default=5, help='Number of neighbors to return')
    p.add_argument('--normalize', action='store_true', help='Normalize query vector with L2 before search')
    p.add_argument('--ef_search', type=int, default=None, help='Set efSearch for HNSW indices at query time')
    args = p.parse_args()

    # Load index
    idx_path = Path(args.index)
    if not idx_path.exists():
        raise FileNotFoundError(f"FAISS index not found: {idx_path}")
    index = faiss.read_index(str(idx_path))
    # If this is an HNSW index, set efSearch for better recall (optional)
    if args.ef_search is not None:
        try:
            index.hnsw.efSearch = int(args.ef_search)
            print(f"Set index.hnsw.efSearch = {args.ef_search}")
        except Exception:
            pass

    # Load ids/meta
    ids = load_ids(args.ids)

    # Load CLIP model and preprocess
    # Handle device fallback if requested cuda is not available
    requested_device = args.device
    if requested_device.startswith('cuda') and not torch.cuda.is_available():
        print("Warning: requested --device cuda but PyTorch was not built with CUDA support. Falling back to cpu.")
        requested_device = 'cpu'
    device = torch.device(requested_device)

    pretrained_tag = args.pretrained if args.pretrained is not None else 'laion2b_s34b_b79k'
    model, _, preprocess = open_clip.create_model_and_transforms(args.model, pretrained=pretrained_tag)
    model.to(device)
    model.eval()

    # Prepare image - test both normal and upside-down orientations
    img = Image.open(args.image).convert('RGB')
    img_upside_down = img.rotate(180, expand=True)
    
    # Encode both orientations
    inp_normal = preprocess(img).unsqueeze(0).to(device)
    inp_upside = preprocess(img_upside_down).unsqueeze(0).to(device)
    
    with torch.no_grad():
        emb_normal = model.encode_image(inp_normal)
        emb_upside = model.encode_image(inp_upside)
        emb_normal = emb_normal.cpu().numpy().astype('float32')
        emb_upside = emb_upside.cpu().numpy().astype('float32')

    if args.normalize:
        faiss.normalize_L2(emb_normal)
        faiss.normalize_L2(emb_upside)

    # Search with both embeddings
    D_normal, I_normal = index.search(emb_normal, args.k)
    D_upside, I_upside = index.search(emb_upside, args.k)

    # Combine results and pick the best matches (lowest distances)
    # Create combined list of (distance, index, orientation) tuples
    combined_results = []
    for dist, idx in zip(D_normal[0], I_normal[0]):
        combined_results.append((float(dist), int(idx), 'normal'))
    for dist, idx in zip(D_upside[0], I_upside[0]):
        combined_results.append((float(dist), int(idx), 'upside-down'))
    
    # Sort by distance (lower is better) and take top k
    combined_results.sort(key=lambda x: x[0])
    top_results = combined_results[:args.k]

    # Print results
    print(f"Query: {args.image}")
    print(f"Checked orientations: normal and upside-down (180°)")
    print(f"\nTop {args.k} matches (best orientation selected):")
    for dist, idx, orientation in top_results:
        info = None
        if ids is not None:
            try:
                # ids may be a numpy array of paths or a list of dicts
                if isinstance(ids, np.ndarray):
                    info = ids[idx]
                elif isinstance(ids, list):
                    info = ids[idx]
                else:
                    info = ids
            except Exception:
                info = ids
        print(f"- idx={idx} dist={dist:.6f} orientation={orientation} info={info}")


if __name__ == '__main__':
    main()
