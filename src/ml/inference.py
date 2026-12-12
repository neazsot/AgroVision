"""Инференс U-Net с той же сеткой тайлов и нормировкой, что при обучении."""
import hashlib
from pathlib import Path

import numpy as np
import torch

from src.ml.unet import SmallUNet, normalize_tile


@torch.inference_mode()
def segment_field(red, nir, valid, model_path):
    with Path(model_path).open("rb") as stream:
        version = hashlib.file_digest(stream, "sha256").hexdigest()
        stream.seek(0)
        checkpoint = torch.load(stream, weights_only=True, map_location="cpu")
    model = SmallUNet().eval()
    model.load_state_dict(checkpoint["state_dict"])
    threshold = float(checkpoint["probability_threshold"])
    if not 0 <= threshold <= 1:
        raise ValueError("Порог вероятности U-Net должен быть в диапазоне [0, 1]")

    labels = np.full(valid.shape, 255, dtype=np.uint8)
    size = 128
    for row in range(0, valid.shape[0], size):
        for col in range(0, valid.shape[1], size):
            window = np.s_[row:row+size, col:col+size]
            usable = valid[window]
            if not usable.any():
                continue
            height, width = usable.shape
            image = torch.zeros(2, size, size)
            image[:, :height, :width] = torch.from_numpy(np.stack((red[window], nir[window])))
            mask = torch.zeros(size, size, dtype=torch.bool)
            mask[:height, :width] = torch.from_numpy(usable)
            logits = model(normalize_tile(image, mask).unsqueeze(0))[0]
            labels[window][usable] = (logits[mask].sigmoid() >= threshold).numpy()

    return labels, {"method": "model", "model_version": version, "threshold": threshold}
