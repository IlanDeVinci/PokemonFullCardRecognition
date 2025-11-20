"""
Create a zip archive containing the dataset folder for uploading to Kaggle.

Usage:
python scripts\package_kaggle_dataset.py --dataset-dir dataset --out dataset_for_kaggle.zip
"""
import argparse
from pathlib import Path
import zipfile


def zipdir(path, ziph):
    # ziph is zipfile handle
    base = Path(path)
    for p in base.rglob('*'):
        if p.is_file():
            ziph.write(p, p.relative_to(base))


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--dataset-dir', required=True)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    ds = Path(args.dataset_dir)
    with zipfile.ZipFile(args.out, 'w', compression=zipfile.ZIP_STORED) as z:
        zipdir(ds, z)
    print('Wrote', args.out)


if __name__ == '__main__':
    main()
