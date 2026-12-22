import torch.nn as nn


class DeeperCNN(nn.Module):
    """Three convolutional blocks, initialized randomly.

    Features are pooled to a 4x4 grid (not 1x1) so the classifier keeps the
    vertical position of edges, which is what a water line is.
    """
    def __init__(self, num_classes=3):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 16, kernel_size=3, padding=1),
            nn.BatchNorm2d(16),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, kernel_size=3, padding=1),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.AdaptiveAvgPool2d((4, 4)),
        )
        self.classifier = nn.Sequential(nn.Dropout(0.3), nn.Linear(64 * 4 * 4, num_classes))

    def forward(self, x):
        return self.classifier(self.features(x).flatten(1))
