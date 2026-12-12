import json
from pathlib import Path
import tempfile
import unittest

import numpy as np
import rasterio
from rasterio.transform import from_origin

from src.geo.baseline import run_baseline


class BaselineTests(unittest.TestCase):
    def analyze(self, values):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / "ndvi.tif"
            out = Path(temp) / "out"
            with rasterio.open(path, "w", driver="GTiff", width=len(values), height=1,
                               count=1, dtype="float32", nodata=-9999, crs="EPSG:32631",
                               transform=from_origin(600000, 5900000, 10, 10)) as dst:
                dst.write(np.array([values], dtype=np.float32), 1)
            summary = run_baseline(path, out, 0.5)
            with rasterio.open(out / "mask.tif") as dst:
                mask = dst.read(1)[0].tolist()
            zones = json.loads((out / "zones.geojson").read_text())["features"]
            return summary, mask, zones

    def test_strict_threshold_and_valid_area(self):
        summary, mask, zones = self.analyze([0, 0.5, 0.5, 1, -9999, np.nan])
        self.assertEqual(mask, [1, 0, 0, 0, 255, 255])
        self.assertEqual(summary["valid_area_ha"], 0.04)
        self.assertEqual(summary["low_ndvi_area_ha"], 0.01)
        self.assertEqual(summary["low_ndvi_percent"], 25)
        self.assertEqual(len(zones), 1)

    def test_constant_field(self):
        summary, mask, zones = self.analyze([0.75, 0.75])
        self.assertEqual((summary["low_ndvi_percent"], mask, zones), (0, [0, 0], []))

    def test_empty_field(self):
        summary, mask, zones = self.analyze([-9999, np.nan])
        self.assertIsNone(summary["threshold"])
        self.assertIsNone(summary["low_ndvi_percent"])
        self.assertEqual((mask, zones), ([255, 255], []))
