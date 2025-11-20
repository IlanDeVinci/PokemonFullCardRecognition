Dataset packaged for Kaggle

Contents produced by the generation scripts:

- `refs/` — standardized reference images (one per card) at 625×800 px. Filenames: `000000.jpg`, `000001.jpg`, ...
- `aug/{id}/` — augmentations for each reference (many images per id). Filenames: `aug_0000.jpg`, ...
- `metadata.csv` — columns `id,name,path,set` mapping id -> original file path and set name.
- `annotations.json` — COCO-like optional file produced by the synth generator (detection)
- `images/` + `labels/` in `dataset_synth/` — synthetic detection dataset for YOLO training (if generated)

How to use on Kaggle

1. Upload the zipped dataset to Kaggle as a Dataset.
2. In a Notebook, attach the dataset and run training or embedding scripts. See README.md for example commands.
