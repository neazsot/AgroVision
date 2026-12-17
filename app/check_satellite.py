import unittest
from datetime import date
from unittest.mock import patch

import numpy as np
from shapely.geometry import Point
from app.report import report
from src.geo.satellite import fetch, summarize


class SatelliteTests(unittest.TestCase):
    def setUp(self):
        self.items = [
            dict(date="2025-06-12", id="A", ndvi=np.array([[0.9, 0.4, np.nan]])),
            dict(date="2025-06-30", id="B", ndvi=np.array([[0.7, np.nan, 0.1]])),
        ]
        for item in self.items:
            item["inside"] = np.ones((1, 3), dtype=bool)

    def test_common_pixels_and_pdf(self):
        common, means = summarize(self.items)
        self.assertEqual(means, [0.9, 0.7])
        self.assertEqual(common.sum(), 1)
        pdf = report(
            self.items,
            common,
            means,
            Point(5, 52),
            [date.fromisoformat(i["date"]) for i in self.items],
        )
        self.assertTrue(pdf.startswith(b"%PDF-"))

    def test_no_overlap(self):
        self.items[0]["ndvi"][0, 0] = np.nan
        with self.assertRaisesRegex(ValueError, "общих"):
            summarize(self.items)

    def test_duplicate_scene(self):
        with self.assertRaisesRegex(ValueError, "даты"):
            summarize([self.items[0]] * 2)

    @patch("src.geo.satellite.search", return_value=[])
    def test_missing_scene(self, search):
        with self.assertRaisesRegex(ValueError, "нет сцены"):
            fetch(Point(5, 52).buffer(0.001).__geo_interface__, [date.today()], 0)

    def test_demo_without_network(self):
        from src.geo.satellite import demo_scenes

        scenes = demo_scenes([date(2025, 6, 12), date(2025, 6, 30)])
        common, means = summarize(scenes)
        self.assertEqual(common.sum(), 523)
        self.assertAlmostEqual(means[1] - means[0], -0.153, places=3)

    def test_catalog_timeout(self):
        import requests

        with patch("src.geo.satellite.search", side_effect=requests.ReadTimeout), patch(
            "src.geo.satellite.bucket_search", return_value=[]
        ) as backup:
            with self.assertRaisesRegex(ValueError, "нет сцены"):
                fetch(Point(5, 52).buffer(0.001).__geo_interface__, [date.today()], 0)
            backup.assert_called_once()
