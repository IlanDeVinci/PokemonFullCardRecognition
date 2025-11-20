Card Segmentation — `card_seg_exp3` share

Contents
- `best.pt`                (copy of your trained weights — you must include this)
- `run_inference.py`       (example Python script to run inference)
- `requirements.txt`       (minimal/python-side requirements)

Quick overview
1. Copy `best.pt` into this folder (it should be the file you trained: `runs/segment/card_seg_exp3/weights/best.pt`).
2. Follow the setup instructions below.
3. Run `run_inference.py` to predict on a single image or a folder of images.

Setup (Windows PowerShell)
1) Install Python 3.8+ (recommended 3.8–3.11).
2) Create and activate a virtual environment:

```powershell
python -m venv venv
.\venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
```

3) Install PyTorch (choose CPU or GPU). Visit https://pytorch.org/get-started/locally/ and follow the recommended command for your system. Example CPU install:

```powershell
pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
```

If you have an NVIDIA GPU, use the command shown on the PyTorch website for your CUDA version.

4) Install the remaining packages:

```powershell
pip install -r requirements.txt
```

Notes: `ultralytics` requires PyTorch to already be available (installed in step 3).

Run inference (Python)
- Single image:

```powershell
python run_inference.py --model best.pt --source "inputtest\1.png" --output runs/inference --imgsz 1024 --conf 0.25 --save
```

- Folder of images:

```powershell
python run_inference.py --model best.pt --source "images\" --output runs/inference --imgsz 1024 --conf 0.25 --save
```

What the script does
- Runs the Ultralytics `YOLO` model in segmentation mode.
- Saves annotated images under `<output>/card_seg_results` (default `runs/inference/card_seg_results`).
- You can inspect `results.masks` and `results.boxes` in Python if you want programmatic access.

Alternative: use the Ultralytics CLI (if you prefer):

```powershell
# single image
yolo task=segment predict model="best.pt" source="inputtest/1.png" imgsz=1024 conf=0.25 save=True

# folder
yolo task=segment predict model="best.pt" source="images/" imgsz=1024 conf=0.25 save=True project="runs/inference" name="card_seg_results"
```

Tips & troubleshooting
- If you see errors importing `ultralytics`, verify PyTorch is installed and importable: `python -c "import torch; print(torch.__version__)"`.
- If you only want bounding boxes (no masks), the same model returns `results.boxes` in Python.
- For non-Python users, consider exporting to ONNX or TorchScript (instructions below).

Optional: export model for non-Python runtimes
- ONNX:
```powershell
# from the same env
python - <<'PY'
from ultralytics import YOLO
YOLO('best.pt').export(format='onnx')
PY
```
- TorchScript similarly: `YOLO('best.pt').export(format='torchscript')`

Packing and sending to friends
- After copying `best.pt` into this folder you can create a zip in PowerShell:

```powershell
Compress-Archive -Path .\card_seg_exp3_share\* -DestinationPath .\card_seg_exp3_share.zip -Force
```

Contact / Attribution
- Share this zip; tell recipients to follow the README steps. If they have GPU and CUDA, recommend installing the GPU-specific PyTorch build.

If you want, I can: copy your `best.pt` into this folder and create the zip for you now. Say yes and I will do that.