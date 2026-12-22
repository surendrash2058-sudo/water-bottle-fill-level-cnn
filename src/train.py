"""Train both custom CNNs with the same settings and a custom epoch loop."""
import argparse
import json
import random
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader
from tqdm import tqdm

from .dataset import BottleDataset
from .model_baseline import BaselineCNN
from .model_deeper import DeeperCNN

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

def run_epoch(model, loader, loss_function, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    total_loss, total_correct, total_examples = 0.0, 0, 0
    for images, labels in tqdm(loader, leave=False):
        images, labels = images.to(device), labels.to(device)
        if training:
            optimizer.zero_grad()
        with torch.set_grad_enabled(training):
            logits = model(images)
            loss = loss_function(logits, labels)
            if training:
                loss.backward()
                optimizer.step()
        batch_size = labels.size(0)
        total_loss += loss.item() * batch_size
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_examples += batch_size
    return total_loss / total_examples, total_correct / total_examples

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/dataset_splits.csv")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--image-size", type=int, default=96)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-augment", action="store_true")
    parser.add_argument("--models", default="models")
    parser.add_argument("--results", default="results")
    parser.add_argument("--only", choices=["baseline", "deeper"])
    args = parser.parse_args()
    models_dir, results_dir = Path(args.models), Path(args.results)

    seed_everything(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    train_set = BottleDataset(args.csv, "train", args.image_size, augment=not args.no_augment)
    validation_set = BottleDataset(args.csv, "validation", args.image_size, augment=False)
    train_loader = DataLoader(train_set, batch_size=args.batch_size, shuffle=True, num_workers=0)
    validation_loader = DataLoader(validation_set, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Inverse-frequency weights (training split only) counter class imbalance.
    counts = np.bincount(train_set.rows["label"], minlength=3)
    class_weights = torch.tensor(counts.sum() / (3 * counts), dtype=torch.float32, device=device)

    history_path = results_dir / "training_history.json"
    history = json.loads(history_path.read_text()) if args.only and history_path.exists() else {}
    for name, model_class in [("baseline", BaselineCNN), ("deeper", DeeperCNN)]:
        if args.only and name != args.only:
            continue
        seed_everything(args.seed)
        model = model_class().to(device)
        loss_function = nn.CrossEntropyLoss(weight=class_weights)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        best_validation_loss = float("inf")
        metrics = {"train_loss": [], "train_accuracy": [], "validation_loss": [], "validation_accuracy": []}

        for epoch in range(args.epochs):
            train_loss, train_accuracy = run_epoch(
                model, train_loader, loss_function, device, optimizer
            )
            validation_loss, validation_accuracy = run_epoch(
                model, validation_loader, loss_function, device
            )
            metrics["train_loss"].append(train_loss)
            metrics["train_accuracy"].append(train_accuracy)
            metrics["validation_loss"].append(validation_loss)
            metrics["validation_accuracy"].append(validation_accuracy)
            print(
                f"{name} | epoch {epoch+1}/{args.epochs} | "
                f"train loss {train_loss:.4f}, acc {train_accuracy:.3f} | "
                f"val loss {validation_loss:.4f}, acc {validation_accuracy:.3f}"
            )
            if validation_loss < best_validation_loss:
                best_validation_loss = validation_loss
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "image_size": args.image_size,
                        "class_names": ["Half Water Level", "Full Water Level", "Overflowing"],
                        "seed": args.seed,
                    },
                    models_dir / f"{name}.pth",
                )
        history[name] = metrics

    with open(history_path, "w", encoding="utf-8") as file:
        json.dump(history, file, indent=2)

    figure, axes = plt.subplots(2, 2, figsize=(12, 8))
    panels = [
        ("train_loss", "Training loss", axes[0, 0]),
        ("validation_loss", "Validation loss", axes[0, 1]),
        ("train_accuracy", "Training accuracy", axes[1, 0]),
        ("validation_accuracy", "Validation accuracy", axes[1, 1]),
    ]
    for metric, title, axis in panels:
        for name, values in history.items():
            axis.plot(values[metric], label=name)
        axis.set_title(title)
        axis.set_xlabel("Epoch")
        axis.legend()
        axis.grid(alpha=0.25)
    figure.tight_layout()
    figure.savefig(results_dir / "training_curves.png", dpi=160)
    plt.close(figure)

if __name__ == "__main__":
    main()
