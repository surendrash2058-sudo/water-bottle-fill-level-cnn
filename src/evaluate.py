"""Evaluate the best validation-selected checkpoints on the held-out test split."""
import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from PIL import Image
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from .dataset import BottleDataset, CLASS_NAMES
from .model_baseline import BaselineCNN
from .model_deeper import DeeperCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/dataset_splits.csv")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--models", default="models")
    parser.add_argument("--results", default="results")
    args = parser.parse_args()
    results_dir = Path(args.results)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    test_set = BottleDataset(args.csv, "test", augment=False)
    test_loader = DataLoader(test_set, batch_size=args.batch_size, shuffle=False)
    results_dir.mkdir(parents=True, exist_ok=True)

    model_specs = [("baseline", BaselineCNN), ("deeper", DeeperCNN)]
    figure, axes = plt.subplots(1, 2, figsize=(11, 4))
    comparison, wrong_examples, reports = [], [], {}

    for axis, (name, model_class) in zip(axes, model_specs):
        checkpoint = torch.load(Path(args.models) / f"{name}.pth", map_location=device)
        model = model_class().to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        true_labels, predicted_labels = [], []
        with torch.no_grad():
            for images, labels in test_loader:
                predictions = model(images.to(device)).argmax(1).cpu().tolist()
                predicted_labels.extend(predictions)
                true_labels.extend(labels.tolist())

        accuracy = accuracy_score(true_labels, predicted_labels)
        matrix = confusion_matrix(true_labels, predicted_labels, labels=[0, 1, 2])
        parameter_count = sum(p.numel() for p in model.parameters() if p.requires_grad)
        comparison.append({
            "model": name,
            "test_accuracy": accuracy,
            "macro_f1": f1_score(true_labels, predicted_labels, average="macro"),
            "trainable_parameters": parameter_count,
        })
        reports[name] = classification_report(
            true_labels, predicted_labels, target_names=CLASS_NAMES,
            output_dict=True, zero_division=0
        )

        axis.imshow(matrix, cmap="Blues")
        axis.set_title(f"{name} (test accuracy {accuracy:.3f})")
        axis.set_xticks(range(3), ["Half", "Full", "Overflow"], rotation=20)
        axis.set_yticks(range(3), ["Half", "Full", "Overflow"])
        axis.set_xlabel("Predicted")
        axis.set_ylabel("True")
        for row in range(3):
            for col in range(3):
                axis.text(col, row, str(matrix[row, col]), ha="center", va="center")

        for index, (truth, prediction) in enumerate(zip(true_labels, predicted_labels)):
            if truth != prediction and sum((w["model"], w["true_class"]) == (name, CLASS_NAMES[truth]) for w in wrong_examples) < 2:
                wrong_examples.append({
                    "model": name,
                    "image": test_set.rows.iloc[index]["path"],
                    "true_class": CLASS_NAMES[truth],
                    "predicted_class": CLASS_NAMES[prediction],
                })
        print(f"\n{name} test report:")
        print(classification_report(
            true_labels, predicted_labels, target_names=CLASS_NAMES, zero_division=0
        ))

    figure.tight_layout()
    figure.savefig(results_dir / "confusion_matrices.png", dpi=160)
    plt.close(figure)

    with open(results_dir / "model_comparison.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=comparison[0].keys())
        writer.writeheader()
        writer.writerows(comparison)
    with open(results_dir / "classification_reports.json", "w", encoding="utf-8") as file:
        json.dump(reports, file, indent=2)
    with open(results_dir / "incorrect_predictions.csv", "w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=["model", "image", "true_class", "predicted_class"])
        writer.writeheader()
        writer.writerows(wrong_examples)

    print("\nModel comparison:", comparison)

    # Save a visual grid of representative incorrect predictions for discussion.
    if wrong_examples:
        examples = wrong_examples
        rows = (len(examples) + 2) // 3
        error_figure, error_axes = plt.subplots(rows, 3, figsize=(12, 4 * rows))
        error_axes = list(error_axes.flat) if hasattr(error_axes, "flat") else [error_axes]
        for axis, example in zip(error_axes, examples):
            with Image.open(example["image"]) as image:
                axis.imshow(image.convert("RGB"))
            axis.set_title(
                f'{example["model"]}: true={example["true_class"]}\n'
                f'predicted={example["predicted_class"]}'
            )
            axis.axis("off")
        for axis in error_axes[len(examples):]:
            axis.axis("off")
        error_figure.tight_layout()
        error_figure.savefig(results_dir / "incorrect_predictions.png", dpi=160)
        plt.close(error_figure)

if __name__ == "__main__":
    main()
