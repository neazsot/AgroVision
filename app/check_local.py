"""Run with python -m unittest app.check_local after installing app dependencies."""
import os
import unittest
from unittest.mock import patch

from streamlit.testing.v1 import AppTest


class LocalDemoTest(unittest.TestCase):
    @patch.dict(os.environ, AGROVISION_LOCAL="1")
    def test_demo(self):
        app = AppTest.from_file("app/main.py", default_timeout=15).run()
        app.button[0].click().run()
        self.assertFalse(app.exception or app.error)
        self.assertEqual([m.value for m in app.metric], ["2.98 га", "0.30 га", "10.07%"])
