import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from src.ml.batch import run_batch


class BatchTests(unittest.TestCase):
    def test_failed_second_field_can_be_retried(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            jobs = [{"id": name, "image": "image.tif", "field": name + ".json"}
                    for name in ("first", "second")]
            manifest = root / "fields.json"
            manifest.write_text(json.dumps(jobs))
            dest = root / "output"
            with patch("src.ml.batch.predict", side_effect=[{}, ValueError("input")]):
                with self.assertRaisesRegex(RuntimeError, "second"):
                    run_batch(manifest, dest)
            self.assertFalse(dest.exists())
            with patch("src.ml.batch.predict", return_value={"method": "baseline"}):
                self.assertTrue(run_batch(manifest, dest).is_file())
            with self.assertRaises(FileExistsError):
                run_batch(manifest, dest)
