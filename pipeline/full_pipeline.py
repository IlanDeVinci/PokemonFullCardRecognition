"""
Minimal end-to-end demo: detect (contour fallback) -> crop to 625x800 -> embed -> search FAISS index

Usage:
python pipeline\full_pipeline.py --image path\to\photo.jpg --index-dir data_index --topk 5
"""
import argparse
from pathlib import Path
import cv2
import numpy as np
import json
import open_clip
import torch
import faiss
from utils.image_utils import find_card_quads_by_contours, four_point_transform
try:
    from scripts.yolo_extract_warp import detect_quads_from_image
except Exception:
    # allow import failure if ultralytics not installed; we'll fallback to contour method
    detect_quads_from_image = None
from PIL import Image


def load_index(index_dir):
    idx = faiss.read_index(str(Path(index_dir) / "faiss.index"))
    meta = json.load(open(Path(index_dir) / "meta.json", "r", encoding="utf8"))
    embs = np.load(Path(index_dir) / "embeddings.npy")
    return idx, meta, embs


def embed_image(model, preprocess, device, img):
    inp = preprocess(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))).unsqueeze(0).to(device)
    with torch.no_grad():
        emb = model.encode_image(inp)
    emb = emb.cpu().numpy()[0]
    emb = emb / np.linalg.norm(emb)
    return emb.astype('float32')


def detect_and_search(image_path, index_dir, model_name="ViT-B-32", device_name="cuda", topk=5):
    # Prefer CUDA when requested and available, otherwise fallback to CPU.
    if isinstance(device_name, str) and device_name.startswith("cuda") and not torch.cuda.is_available():
        print("CUDA requested but not available — falling back to CPU")
        device_name = "cpu"
    device = torch.device(device_name)
    model, _, preprocess = open_clip.create_model_and_transforms(model_name, pretrained="laion2b_s34b_b79k")
    model.to(device).eval()
    idx, meta, _ = load_index(index_dir)

    img = cv2.imread(str(image_path))
    quads = []
    # If user provided a YOLO weights path via env or args, prefer that
    # (full_pipeline CLI later can accept yolo_weights path)
    # Here we check for an attribute in the module-level args via closure: if detect_quads_from_image is present
    # the CLI will pass yolo_weights via `pipeline_args` in main; to keep function simple, we will rely on
    # an attribute `detect_quads_from_image` and expect `yolo_weights` in global namespace passed externally.
    # We'll inspect a module-level variable `DETECTOR_WEIGHTS` if present on this module.
    yolo_weights = globals().get('DETECTOR_WEIGHTS', None)
    if yolo_weights and detect_quads_from_image is not None:
        try:
            quads = detect_quads_from_image(image_path, yolo_weights, device=device_name, imgsz=1024, conf=0.25)
        except Exception as e:
            print(f"YOLO detection failed ({e}), falling back to contour-based detection")
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            blur = cv2.GaussianBlur(gray, (5, 5), 0)
            _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
            quads = find_card_quads_by_contours(th)
    else:
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        blur = cv2.GaussianBlur(gray, (5, 5), 0)
        _, th = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        quads = find_card_quads_by_contours(th)
    results = []
    for q in quads:
        try:
            warp = four_point_transform(img, q, w=625, h=800)
            emb = embed_image(model, preprocess, device, warp)
            D, I = idx.search(np.expand_dims(emb, 0), topk)
            hits = []
            for dist, iid in zip(D[0], I[0]):
                hits.append({"meta": meta[int(iid)], "score": float(dist)})
            results.append({"bbox": q.tolist(), "hits": hits})
        except Exception as e:
            print(f"Error processing quad: {e}")
    return results


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--image", required=True)
    p.add_argument("--index-dir", required=True)
    p.add_argument("--model", default="ViT-B-32")
    p.add_argument("--device", default="cuda")
    p.add_argument("--topk", type=int, default=5)
    args = p.parse_args()
    res = detect_and_search(args.image, args.index_dir, model_name=args.model, device_name=args.device, topk=args.topk)
    print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
