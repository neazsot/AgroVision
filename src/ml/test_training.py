"""Проверки ML-зависимостей: python -m unittest src.ml.test_training."""
import unittest

import torch

from src.ml.train import evaluate
from src.ml.unet import normalize_tile


class TrainingTests(unittest.TestCase):
    def test_padding_does_not_change_normalization(self):
        image = torch.tensor([[[1., 3., 99.]], [[8., 8., 7.]]])
        valid = torch.tensor([[True, True, False]])
        expected = torch.tensor([[[-1., 1., 0.]], [[0., 0., 0.]]])
        torch.testing.assert_close(normalize_tile(image, valid), expected)

    def test_metrics_ignore_padding_and_combine_tiles_of_one_field(self):
        logits = torch.tensor([[[1., 1., -1.]], [[-1., 1., -1.]]])
        masks = torch.tensor([[[1, 255, 1]], [[0, 0, 255]]])
        metrics, fields = evaluate(torch.nn.Identity(), [(logits, masks, ["A", "A"])], 0.5)
        self.assertEqual(fields["A"], metrics)
        self.assertEqual([metrics[key] for key in ("tp", "fp", "fn", "tn")], [1]*4)
        self.assertEqual(metrics["dice"], 0.5)
