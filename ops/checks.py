"""Smoke checks for the Compose services and the local Prefect flow."""
import csv
import json
import os
from pathlib import Path

import numpy as np
import pytest
import requests

from api.tests.test_api import inputs


@pytest.fixture
def batch_manifest(tmp_path, inputs):
    image, field = inputs
    (tmp_path / "image.tif").write_bytes(image)
    (tmp_path / "field.geojson").write_bytes(field)
    manifest = tmp_path / "fields.json"
    manifest.write_text(json.dumps([{"id": "demo", "image": "image.tif", "field": "field.geojson"}]))
    return manifest


def test_compose_api_and_ui(inputs):
    image, field = inputs
    response = requests.post(
        "http://127.0.0.1:8000/predict",
        files={"image": ("image.tif", image), "field": ("field.geojson", field)},
        data={"method": "baseline"},
        timeout=30,
    )
    response.raise_for_status()
    assert response.json()["summary"]["valid_area_ha"] == 0.25
    assert requests.get("http://127.0.0.1:8501/_stcore/health", timeout=10).ok


def test_prefect_flow(batch_manifest, tmp_path):
    from prefect.testing.utilities import prefect_test_harness

    from flows.batch import batch_flow

    with prefect_test_harness():
        result = batch_flow(batch_manifest, tmp_path / "completed")
        with result.open(newline="", encoding="utf-8") as stream:
            row, = csv.DictReader(stream)
        assert row["id"] == "demo"
        assert (result.parent / row["directory"] / "zones.geojson").is_file()
        (tmp_path / "image.tif").write_bytes(b"broken raster")
        with pytest.raises(RuntimeError, match="demo"):
            batch_flow(batch_manifest, tmp_path / "failed")
        assert not (tmp_path / "failed").exists()


def test_training_reaches_mlflow(tmp_path):
    import mlflow
    from mlflow.tracking import MlflowClient

    from src.ml.train import train

    dataset = tmp_path / "dataset"
    dataset.mkdir()
    random = np.random.default_rng(42)
    fields = []
    for split in ("train", "validation", "test"):
        images = random.random((2, 128, 128), dtype=np.float32)
        labels = (images[0] > 0.8).astype(np.uint8)
        tile = f"{split}.npz"
        np.savez_compressed(dataset / tile, image=images, mask=labels)
        fields.append({"id": split, "split": split, "tiles": [{"path": tile}]})
    (dataset / "manifest.json").write_text(json.dumps({"fields": fields}))
    config_path = Path(__file__).resolve().parents[1] / "configs/unet-weighted.json"
    config = json.loads(config_path.read_text())
    config.update(epochs=1, batch_size=1)
    output = tmp_path / "model"
    output.mkdir()
    mlflow.set_tracking_uri(os.environ["MLFLOW_TRACKING_URI"])
    mlflow.set_experiment("AgroVision CI smoke")
    with mlflow.start_run() as run:
        train(dataset, output, config, tracker=mlflow)

    client = MlflowClient()
    stored = client.get_run(run.info.run_id)
    assert stored.data.params["epochs"] == "1"
    assert "test_dice" in stored.data.metrics
    assert {item.path for item in client.list_artifacts(run.info.run_id)} >= {"unet.pt", "metrics.json"}
