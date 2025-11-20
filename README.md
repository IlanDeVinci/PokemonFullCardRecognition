# PokemonFullCardAI — Minimal MVP

This repository implements a practical MVP based on the provided `info.txt` and the `card_images_jpg/` dataset. It includes scripts to:

- compute OpenCLIP embeddings and build a FAISS index;
- detect and perspective-warp individual cards to exactly 625×800;
- synthesize multi-card images + simple COCO-style bbox annotations for YOLO training;
- run a minimal end-to-end pipeline (detect → crop → embed → search).

Quick setup (Windows PowerShell):

```powershell
python -m venv .venv; .\.venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
```

Index the reference images (build embeddings + FAISS index):

```powershell
python scripts\clip_faiss.py --refs-dir card_images_jpg --out-dir data_index --model ViT-B-32 --device cpu
```

Create perspective-corrected crops from photos (example):

```powershell
python scripts\extract_warp.py --in-dir card_images_jpg --out-dir pipeline\crops --force
```

Generate synthetic multi-card images for detection dataset (example):

```powershell
python scripts\yolo_dataset_gen.py --refs-dir card_images_jpg --out-dir dataset_synth --count 200
```

```powershell
python pipeline\full_pipeline.py --image path\to\photo.jpg --index-dir data_index --topk 5
```

YOLOv11 detection (train & inference)

```powershell
# Create `data.yaml` pointing to your `dataset_synth/images` and `dataset_synth/annotations.json` (COCO format)
yolo detect train data=data.yaml model=yolo11m.pt imgsz=1024 epochs=40 batch=8
```

- Inference + extraction (requires a trained `best.pt`):

```powershell
python scripts\yolo_extract_warp.py --weights path\to\best.pt --source path\to\photo.jpg --out-dir pipeline\crops --device cuda
```

Alternatively the pipeline can use YOLO detection directly (pass weights):

```powershell
# set `DETECTOR_WEIGHTS` in environment or pass it to the script wrapper
python pipeline\full_pipeline.py --image path\to\photo.jpg --index-dir data_index --topk 5 --device cuda
# (before running, set Python global in module if running interactively: DETECTOR_WEIGHTS='path\\to\\best.pt')
```

Files added:

- `requirements.txt` — dependencies
- `scripts/clip_faiss.py` — build embeddings and FAISS index
- `scripts/extract_warp.py` — detect cards and warp to 625×800
- `scripts/yolo_dataset_gen.py` — simple synthetic dataset generator for det training
- `pipeline/full_pipeline.py` — end-to-end demo script
- `utils/image_utils.py` — helper image functions

Notes & next steps:

- Training a YOLOv8-seg model is out-of-scope for this automated scaffold (requires dataset curation and GPU training). Use the synthetic dataset produced by `yolo_dataset_gen.py` and Ultralytics CLI per `info.txt` to train.
- The CLIP+FAISS script supports CPU-only operation; GPU will speed up embedding.

If you want, I can:

- run local checks (if you want me to execute anything here), or
- add a `docker-compose` / Windows-friendly runner, or
- scaffold a FastAPI endpoint to serve the pipeline.
