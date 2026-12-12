"""Регрессия для стыков тайлов, заполнения NoData и порога из весов."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from src.ml.inference import segment_field
from src.ml.unet import SmallUNet


class InferenceTests(unittest.TestCase):
    def test_partial_tiles_and_empty_tiles(self):
        model = SmallUNet()
        for parameter in model.parameters():
            torch.nn.init.zeros_(parameter)
        valid = np.zeros((130, 131), dtype=bool)
        valid[127:130, 129:] = True
        band = np.ones(valid.shape, dtype=np.float32)
        with TemporaryDirectory() as folder:
            path = Path(folder) / "model.pt"
            for threshold, expected in [(0.5, 1), (0.6, 0)]:
                with self.subTest(threshold=threshold):
                    torch.save({"state_dict": model.state_dict(),
                                "probability_threshold": threshold}, path)
                    result, metadata = segment_field(band, band, valid, path)
                    np.testing.assert_array_equal(result, np.where(valid, expected, 255))
                    self.assertEqual(metadata["threshold"], threshold)
