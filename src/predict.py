"""Run inference on user phone images. This script never trains or updates weights."""
import argparse
import csv
from pathlib import Path

from PIL import Image
import matplotlib.pyplot as plt
import torch
from torchvision import transforms

from .dataset import CLASS_NAMES
from .model_baseline import BaselineCNN
from .model_deeper import DeeperCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--input", default="data/phone_test_images")
    parser.add_argument("--models", default="models")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rows = []
    input_root = Path(args.input)
    if not input_root.exists():
        raise SystemExit(f"Input folder does not exist: {input_root}")

    for model_name, model_class in [("baseline", BaselineCNN), ("deeper", DeeperCNN)]:
        checkpoint = torch.load(Path(args.models) / f"{model_name}.pth", map_location=device)
        image_size = checkpoint.get("image_size", 96)
        transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
        ])
        model = model_class().to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        for image_path in sorted(input_root.rglob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp", ".bmp"}:
                continue
            with Image.open(image_path) as image:
                tensor = transform(image.convert("RGB")).unsqueeze(0).to(device)
            with torch.no_grad():
                probabilities = torch.softmax(model(tensor), dim=1)[0].cpu().tolist()
            predicted = int(max(range(len(probabilities)), key=probabilities.__getitem__))
            rows.append({
                "model": model_name,
                "image": str(image_path),
                "predicted_class": CLASS_NAMES[predicted],
                "confidence": probabilities[predicted],
                "half_probability": probabilities[0],
                "full_probability": probabilities[1],
                "overflowing_probability": probabilities[2],
            })
            print(f"{model_name}: {image_path} -> {CLASS_NAMES[predicted]} ({probabilities[predicted]:.3f})")

    Path("results").mkdir(exist_ok=True)
    if rows:
        with open("results/phone_predictions.csv", "w", newline="", encoding="utf-8") as file:
            writer = csv.DictWriter(file, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
    else:
        print("No supported images found. Add photos under half/, full/ and overflowing/.")
        return

    # A compact side-by-side real-world prediction sheet for the report.
    selected_paths = list(dict.fromkeys(row["image"] for row in rows))[:8]
    figure, axes = plt.subplots(3, max(1, len(selected_paths)),
                                figsize=(3 * max(1, len(selected_paths)), 9))
    if len(selected_paths) == 1:
        axes = axes.reshape(3, 1)
    for column, image_path in enumerate(selected_paths):
        with Image.open(image_path) as image:
            photo = image.convert("RGB")
        axes[0, column].imshow(photo)
        axes[0, column].set_title("Original phone photo")
        for row_index, model_name in enumerate(["baseline", "deeper"], start=1):
            match = next((item for item in rows
                          if item["image"] == image_path and item["model"] == model_name), None)
            label = match["predicted_class"] if match else "No result"
            confidence = match["confidence"] if match else 0.0
            axes[row_index, column].imshow(photo)
            axes[row_index, column].set_title(f"{model_name}: {label} ({confidence:.2f})")
        for row_index in range(3):
            axes[row_index, column].axis("off")
    figure.tight_layout()
    figure.savefig("results/phone_predictions.png", dpi=160)
    plt.close(figure)

if __name__ == "__main__":
    main()
