"""Двухуровневая U-Net для тайлов B4/B8."""
import torch
from torch import nn


def conv_block(inputs, outputs):
    return nn.Sequential(
        nn.Conv2d(inputs, outputs, 3, padding=1), nn.ReLU(),
        nn.Conv2d(outputs, outputs, 3, padding=1), nn.ReLU(),
    )


class SmallUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.first = conv_block(2, 8)
        self.second = conv_block(8, 16)
        self.pool = nn.MaxPool2d(2)
        self.center = conv_block(16, 32)
        self.up2 = nn.ConvTranspose2d(32, 16, 2, stride=2)
        self.decode2 = conv_block(32, 16)
        self.up1 = nn.ConvTranspose2d(16, 8, 2, stride=2)
        self.decode1 = conv_block(16, 8)
        self.output = nn.Conv2d(8, 1, 1)

    def forward(self, image):
        first = self.first(image)
        second = self.second(self.pool(first))
        center = self.center(self.pool(second))
        coarse = self.decode2(torch.cat([second, self.up2(center)], dim=1))
        fine = self.decode1(torch.cat([first, self.up1(coarse)], dim=1))
        return self.output(fine).squeeze(1)


def normalize_tile(image, valid):
    """Нормировать по наблюдаемой части тайла, исключив облака и заполнение."""
    result = torch.zeros_like(image)
    if valid.any():
        pixels = image[:, valid]
        result[:, valid] = (pixels - pixels.mean(1, keepdim=True)) / pixels.std(
            1, correction=0, keepdim=True
        ).clamp_min(1e-4)
    return result
