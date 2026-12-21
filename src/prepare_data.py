"""Prepare stratified train/validation/test splits from the Kaggle class folders."""
import argparse
import hashlib
from pathlib import Path

import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from .dataset import CLASS_NAMES, label_from_folder

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}

def file_digest(path):
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", required=True, help="Extracted Kaggle dataset root")
    parser.add_argument("--output", default="data/processed")
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    source = Path(args.source).expanduser().resolve()
    output = Path(args.output)
    if not source.is_dir():
        raise SystemExit(f"Dataset folder does not exist: {source}")
    output.mkdir(parents=True, exist_ok=True)

    class_dirs = []
    for folder in source.rglob("*"):
        if folder.is_dir():
            try:
                label = label_from_folder(folder.name)
                class_dirs.append((folder, label))
            except ValueError:
                pass
    if not class_dirs:
        raise SystemExit("No class folders found. Inspect the extracted Kaggle folder names and update CLASS_ALIASES in src/dataset.py.")

    records, seen_hashes = [], {}
    for class_dir, label in class_dirs:
        for path in class_dir.rglob("*"):
            if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
                continue
            try:
                digest = file_digest(path)
                if digest in seen_hashes:
                    previous = seen_hashes[digest]
                    print(f"Duplicate image skipped: {path} (same content as {previous})")
                    continue
                with Image.open(path) as image:
                    image.verify()
                seen_hashes[digest] = path
                records.append({
                    "source_path": str(path.resolve()),
                    "label": label,
                    "class_name": CLASS_NAMES[label],
                    "digest": digest,
                })
            except Exception as error:
                print(f"Unreadable image skipped: {path} ({error})")

    frame = pd.DataFrame(records)
    if frame.empty:
        raise SystemExit("No readable images found.")
    counts = frame["label"].value_counts()
    missing = [CLASS_NAMES[i] for i in range(3) if counts.get(i, 0) == 0]
    if missing:
        raise SystemExit(f"Missing class images: {missing}")
    if counts.min() < 3:
        raise SystemExit("Each class needs at least 3 images for a stratified 70/15/15 split.")

    print("Original usable image counts:")
    print(frame["class_name"].value_counts().reindex(CLASS_NAMES, fill_value=0))

    train, remainder = train_test_split(
        frame, test_size=0.30, random_state=args.seed, stratify=frame["label"]
    )
    validation, test = train_test_split(
        remainder, test_size=0.50, random_state=args.seed, stratify=remainder["label"]
    )
    train, validation, test = train.copy(), validation.copy(), test.copy()
    train["split"], validation["split"], test["split"] = "train", "validation", "test"
    split_frame = pd.concat([train, validation, test], ignore_index=True)

    rows = []
    for row in split_frame.itertuples(index=False):
        destination = output / row.split / str(row.label) / f"{row.digest[:16]}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(row.source_path) as image:
            image.convert("RGB").resize(
                (args.image_size, args.image_size), Image.Resampling.LANCZOS
            ).save(destination, format="JPEG", quality=95)
        rows.append({
            "path": destination.as_posix(),
            "label": int(row.label),
            "class_name": row.class_name,
            "split": row.split,
            "source_path": row.source_path,
            "sha256": row.digest,
        })

    output_csv = Path("data/dataset_splits.csv")
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    result = pd.DataFrame(rows).sample(frac=1, random_state=args.seed)
    result.to_csv(output_csv, index=False)
    print("\nSplit counts:")
    print(result.groupby(["split", "class_name"]).size().unstack(fill_value=0))
    print(f"\nWrote {output_csv} and resized images under {output}")

if __name__ == "__main__":
    main()
