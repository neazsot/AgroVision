import unittest

import numpy as np

from src.geo.ndvi import calculate_ndvi


class NdviTests(unittest.TestCase):
    def test_unsigned_channels_preserve_sign_and_sum(self):
        red = np.array([[10000, 30000, 40000]], dtype=np.uint16)
        nir = np.array([[30000, 10000, 40000]], dtype=np.uint16)
        result = calculate_ndvi(red, nir, np.ones(red.shape, dtype=bool))
        np.testing.assert_allclose(result, [[0.5, -0.5, 0]])

    def test_nodata_mask_and_zero_denominator(self):
        red = [[0, -9999, np.nan, 0.2, 0]]
        nir = [[0, 0.6, 0.6, np.inf, 0.5]]
        valid = [[True, False, True, True, True]]
        result = calculate_ndvi(red, nir, valid)
        np.testing.assert_allclose(result, [[np.nan, np.nan, np.nan, np.nan, 1]])

    def test_grid_shapes_must_match(self):
        with self.assertRaises(ValueError):
            calculate_ndvi([[1, 2]], [[3]], [[True, True]])
        with self.assertRaises(ValueError):
            calculate_ndvi([[1, 2]], [[3, 4]], [[True]])

    def test_integer_mask_is_rejected(self):
        with self.assertRaises(TypeError):
            calculate_ndvi([[1]], [[2]], [[255]])
