"""Prepare leakage-safe, stratified 70/15/15 splits from the Kaggle class folders."""
import argparse
import hashlib
import random
from pathlib import Path

import numpy as np
import pandas as pd

from .dataset import CLASS_NAMES, label_from_folder, load_rgb

IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
NEAR_DUPLICATE_BITS = 20  # max differing bits (of 256) in the difference hash


def difference_hash(image):
    pixels = np.asarray(image.convert("L").resize((17, 16)), dtype=int)
    return (pixels[:, 1:] > pixels[:, :-1]).ravel()


def group_near_duplicates(hashes):
    """Union-find: images with similar hashes get the same group id."""
    parent = list(range(len(hashes)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(len(hashes)):
        for j in range(i + 1, len(hashes)):
            if np.count_nonzero(hashes[i] != hashes[j]) <= NEAR_DUPLICATE_BITS:
                parent[find(i)] = find(j)
    return [find(i) for i in range(len(hashes))]


def assign_splits(frame, seed):
    """Give each whole group to one split, filling each class towards 70/15/15."""
    targets = {"train": 0.70, "validation": 0.15, "test": 0.15}
    totals = frame["label"].value_counts()
    filled = {(s, c): 0 for s in targets for c in range(3)}
    groups = [g for _, g in frame.groupby("group")]
    random.Random(seed).shuffle(groups)
    groups.sort(key=len, reverse=True)  # place large groups first
    split_of = {}
    for group in groups:
        label = int(group["label"].mode()[0])
        split = max(targets, key=lambda s: (targets[s] * totals[label] - filled[s, label]) / targets[s])
        filled[split, label] += len(group)
        split_of.update({index: split for index in group.index})
    return pd.Series(split_of).sort_index()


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

    records, hashes, images, seen = [], [], [], set()
    for path in sorted(source.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in IMAGE_EXTENSIONS:
            continue
        try:
            label = label_from_folder(path.parent.name)
        except ValueError:
            print(f"Skipped, unknown class folder: {path}")
            continue
        digest = hashlib.sha256(path.read_bytes()).hexdigest()
        if digest in seen:
            print(f"Exact duplicate skipped: {path.name}")
            continue
        try:
            image = load_rgb(path)
        except Exception as error:
            print(f"Unreadable image skipped: {path} ({error})")
            continue
        seen.add(digest)
        hashes.append(difference_hash(image))
        images.append(image.resize((args.image_size, args.image_size)))
        records.append({"source_path": path.relative_to(source).as_posix(), "label": label,
                        "class_name": CLASS_NAMES[label], "sha256": digest})

    frame = pd.DataFrame(records)
    if frame.empty or frame["label"].nunique() < 3:
        raise SystemExit("Images for all three classes are required.")
    frame["group"] = group_near_duplicates(hashes)
    frame["split"] = assign_splits(frame, args.seed)

    paths = []
    for image, row in zip(images, frame.itertuples()):
        destination = output / row.split / str(row.label) / f"{row.sha256[:16]}.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        image.save(destination, quality=95)
        paths.append(destination.as_posix())
    frame.insert(0, "path", paths)

    Path("data").mkdir(exist_ok=True)
    frame.to_csv("data/dataset_splits.csv", index=False)
    print("Usable images:", len(frame), "| near-duplicate groups:", frame["group"].nunique())
    print(frame.groupby(["split", "class_name"]).size().unstack(fill_value=0))


if __name__ == "__main__":
    main()
