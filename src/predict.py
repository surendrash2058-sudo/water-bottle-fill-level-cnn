"""Run inference on user phone images. This script never trains or updates weights."""
import argparse
import csv
from pathlib import Path

from PIL import Image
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

if __name__ == "__main__":
    main()
