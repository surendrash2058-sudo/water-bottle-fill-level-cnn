from PIL import Image, ImageOps
from torch.utils.data import Dataset
from torchvision import transforms

CLASS_NAMES = ["Half Water Level", "Full Water Level", "Overflowing"]
CLASS_ALIASES = {
    "half": 0, "half water level": 0, "half_water_level": 0,
    "full": 1, "full water level": 1, "full_water_level": 1,
    "overflowing": 2, "overflow": 2,
}

def normalize_folder_name(name):
    return " ".join(name.lower().replace("-", " ").replace("_", " ").split())

def label_from_folder(name):
    key = normalize_folder_name(name)
    if key not in CLASS_ALIASES:
        raise ValueError(f"Unknown class folder: {name}")
    return CLASS_ALIASES[key]

def load_rgb(path):
    """Open an image upright (EXIF) with any transparent background made white."""
    with Image.open(path) as im:
        rgba = ImageOps.exif_transpose(im).convert("RGBA")
    white = Image.new("RGBA", rgba.size, "white")
    return Image.alpha_composite(white, rgba).convert("RGB")

def make_transforms(train=False, image_size=96):
    ops = [transforms.Resize((image_size, image_size))]
    if train:
        ops += [
            transforms.RandomHorizontalFlip(p=0.5),
            transforms.RandomRotation(8),
            transforms.ColorJitter(brightness=0.12, contrast=0.12, saturation=0.08),
        ]
    ops.append(transforms.ToTensor())  # RGB values become floats in [0, 1].
    return transforms.Compose(ops)

class BottleDataset(Dataset):
    def __init__(self, csv_path="data/dataset_splits.csv", split="train",
                 image_size=96, augment=False):
        import pandas as pd
        self.rows = pd.read_csv(csv_path)
        self.rows = self.rows[self.rows["split"] == split].reset_index(drop=True)
        if self.rows.empty:
            raise RuntimeError(f"No images found for split '{split}' in {csv_path}")
        self.transform = make_transforms(
            train=(augment and split == "train"), image_size=image_size
        )

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows.iloc[index]
        image = load_rgb(row["path"])
        return self.transform(image), int(row["label"])
