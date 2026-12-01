
import torch.nn as nn


class SmallCNN(nn.Module):

    def __init__(self, n_classes=3):
        super().__init__()

        def block(in_channels, out_channels):
            return nn.Sequential(
                nn.Conv2d(
                    in_channels,
                    out_channels,
                    kernel_size=3,
                    padding=1
                ),
                nn.ReLU(),
                nn.MaxPool2d(kernel_size=2)
            )

        # Three convolutional blocks
        self.features = nn.Sequential(
            block(3, 16),
            block(16, 32),
            block(32, 64)
        )

        # Classification head
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(64, n_classes)
        )

    def forward(self, x):
        x = self.features(x)
        x = self.head(x)
        return x
