"""Run with python -m unittest app.check_local after installing app dependencies."""
import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class LocalDemoTest(unittest.TestCase):
    @patch.dict(os.environ, AGROVISION_LOCAL="1")
    def test_demo(self):
        app = AppTest.from_file("app/main.py", default_timeout=15).run()
        app.radio[0].set_value("Анализ").run()
        app.button[0].click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual([m.value for m in app.metric], ["2.98 га", "0.30 га", "10.07%"])

    @patch.dict(os.environ, AGROVISION_LOCAL="1")
    def test_training_and_prediction(self):
        from tempfile import TemporaryDirectory
        from pathlib import Path
        import importlib.util
        if not Path("data/field_dataset/manifest.json").exists() or not importlib.util.find_spec("torch"):
            self.skipTest("Requires field_dataset and PyTorch")
        with TemporaryDirectory() as folder, patch("app.training.MODELS", Path(folder)):
            app = AppTest.from_file("app/main.py", default_timeout=60).run()
            app.radio[0].set_value("Обучение").run()
            app.number_input[0].set_value(1).run()
            app.button[0].click().run()
            self.assertTrue(app.success)
            app.radio[0].set_value("Анализ").run()
            app.radio[2].set_value("U-Net").run()
            app.button[0].click().run()
            self.assertFalse(app.exception or app.error)
            self.assertEqual(app.metric[0].value, "2.98 га")
