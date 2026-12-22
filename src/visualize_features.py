"""Visualize trained convolution kernels and intermediate feature maps."""
import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torch import nn

from .dataset import BottleDataset
from .model_baseline import BaselineCNN
from .model_deeper import DeeperCNN

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/dataset_splits.csv")
    args = parser.parse_args()
    Path("results").mkdir(exist_ok=True)

    test_set = BottleDataset(args.csv, "test", augment=False)
    image, _ = test_set[0]
    batch = image.unsqueeze(0)

    for name, model_class in [("baseline", BaselineCNN), ("deeper", DeeperCNN)]:
        checkpoint = torch.load(f"models/{name}.pth", map_location="cpu")
        model = model_class()
        model.load_state_dict(checkpoint["model_state"])
        model.eval()

        conv_layers = [layer for layer in model.features if isinstance(layer, nn.Conv2d)]
        first_weights = conv_layers[0].weight.detach()
        figure, axes = plt.subplots(2, 8, figsize=(12, 3))
        for index, axis in enumerate(axes.flat):
            kernel = first_weights[index].permute(1, 2, 0).numpy()
            limit = abs(first_weights).max().item()
            axis.imshow(kernel / (2 * limit) + 0.5)
            axis.set_title(f"Filter {index + 1}")
            axis.axis("off")
        figure.suptitle(f"{name}: learned first-layer filters")
        figure.tight_layout()
        figure.savefig(f"results/{name}_learned_filters.png", dpi=160)
        plt.close(figure)

        activations = []
        value = batch
        with torch.no_grad():
            for layer in model.features:
                value = layer(value)
                if isinstance(layer, nn.ReLU):
                    activations.append(value[0].clone())

        figure, axes = plt.subplots(len(activations), 8, figsize=(12, 2.2 * len(activations)))
        if len(activations) == 1:
            axes = [axes]
        for row, activation in enumerate(activations):
            for col, axis in enumerate(axes[row]):
                axis.imshow(activation[col].numpy(), cmap="viridis")
                axis.axis("off")
            axes[row][0].set_ylabel(f"Block {row + 1}")
        figure.suptitle(f"{name}: intermediate feature maps")
        figure.tight_layout()
        figure.savefig(f"results/{name}_feature_maps.png", dpi=160)
        plt.close(figure)

if __name__ == "__main__":
    main()
