import os
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd

from torch.utils.data import Dataset


class RamanDataset(Dataset):
    def __init__(self, samples):
        self.data = []

        for s in samples:
            cube = pd.read_pickle(s["raman"]).astype(np.float32)
            labels = pd.read_pickle(s["labels"]).astype(np.int64)

            cube = (cube - cube.mean((0, 1))) / (cube.std((0, 1)) + 1e-6)

            X = torch.from_numpy(cube).permute(2, 0, 1)
            y = torch.from_numpy(labels)

            self.data.append((X, y))

    def __len__(self):
        return len(self.data)

    def __getitem__(self, i):
        return self.data[i]


class SpectralUNet(nn.Module):
    def __init__(self, n_bands, n_classes=3):
        super().__init__()

        # Spectral encoder: Raman bands -> learned spectral features
        self.spectral = nn.Sequential(
            nn.Conv2d(n_bands, 32, 1), nn.ReLU(),
            nn.Conv2d(32, 16, 1), nn.ReLU()
        )

        # Tiny U-Net
        self.enc = nn.Sequential(
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )

        self.down = nn.Sequential(
            nn.MaxPool2d(2),
            nn.Conv2d(16, 32, 3, padding=1), nn.ReLU()
        )

        self.dec = nn.Sequential(
            nn.Conv2d(48, 16, 3, padding=1), nn.ReLU(),
            nn.Conv2d(16, 16, 3, padding=1), nn.ReLU()
        )

        self.out = nn.Conv2d(16, n_classes, 1)

    def forward(self, x):
        x = self.spectral(x)
        skip = self.enc(x)
        x = self.down(skip)
        x = F.interpolate(x, size=skip.shape[-2:], mode="bilinear",
                          align_corners=False)
        x = self.dec(torch.cat([x, skip], dim=1))
        return self.out(x)

class SpectralSpatialNet(nn.Module):

    def __init__(
        self,
        n_bands,
        n_classes=3,
        spatial_layers=3,
        width=32
    ):
        super().__init__()

        self.spectral = nn.Sequential(
            nn.Conv2d(n_bands, 64, 1),
            nn.ReLU(),

            nn.Conv2d(64, width, 1),
            nn.ReLU(),
        )

        spatial = []

        for _ in range(spatial_layers):
            spatial += [
                nn.Conv2d(
                    width,
                    width,
                    3,
                    padding=1
                ),
                nn.ReLU()
            ]

        self.spatial = nn.Sequential(*spatial)

        self.out = nn.Conv2d(
            width,
            n_classes,
            1
        )

    def forward(self, x):
        x = self.spectral(x)
        x = self.spatial(x)
        return self.out(x)


class SpectralOnlyNet(nn.Module):
    def __init__(self, n_bands, n_classes=3):
        super().__init__()

        self.net = nn.Sequential(
            nn.Conv2d(n_bands, 32, 1),
            nn.ReLU(),

            nn.Conv2d(32, 16, 1),
            nn.ReLU(),

            nn.Conv2d(16, n_classes, 1)
        )

    def forward(self, x):
        return self.net(x)