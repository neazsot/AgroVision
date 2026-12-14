import json
from concurrent.futures import ThreadPoolExecutor

import numpy as np
import pytest
import rasterio
from fastapi.testclient import TestClient
from rasterio.transform import from_origin
from rasterio.warp import transform_geom

from api.main import app


@pytest.fixture
def inputs(tmp_path):
    image = tmp_path / "image.tif"
    with rasterio.open(
        image, "w", driver="GTiff", height=5, width=5, count=2,
        dtype="uint16", crs="EPSG:32631", transform=from_origin(500000, 5000050, 10, 10),
    ) as dst:
        dst.write(np.arange(1, 26, dtype=np.uint16).reshape(5, 5), 1)
        dst.write(np.full((5, 5), 30, dtype=np.uint16), 2)
    projected = {"type": "Polygon", "coordinates": [[
        (500000, 5000000), (500050, 5000000), (500050, 5000050),
        (500000, 5000050), (500000, 5000000),
    ]]}
    return image.read_bytes(), json.dumps(transform_geom("EPSG:32631", "EPSG:4326", projected)).encode()


def request(inputs, method="baseline"):
    image, field = inputs
    return TestClient(app).post(
        "/predict", data={"method": method},
        files={"image": ("image.tif", image), "field": ("field.geojson", field)},
    )


def test_health():
    response = TestClient(app).get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_parallel_baseline(inputs):
    with ThreadPoolExecutor(max_workers=2) as pool:
        first, second = pool.map(request, [inputs, inputs])
    assert first.status_code == second.status_code == 200
    result = first.json()
    assert result == second.json()
    assert result["summary"]["valid_area_ha"] == 0.25
    assert result["summary"]["method"] == "baseline"
    assert result["zones"]["type"] == "FeatureCollection"
    longitude, latitude = result["zones"]["features"][0]["geometry"]["coordinates"][0][0]
    assert 2 < longitude < 4 and 44 < latitude < 46


def test_invalid_requests(inputs, monkeypatch, tmp_path):
    image, field = inputs
    for files, method in [((b"bad tiff", field), "baseline"),
                          ((image, b"{}"), "baseline"), (inputs, "other")]:
        assert request(files, method).status_code == 422
    monkeypatch.setenv("AGROVISION_MODEL_PATH", str(tmp_path / "missing.pt"))
    assert request(inputs, "model").status_code == 503


def test_model(inputs, monkeypatch, tmp_path):
    import torch

    from src.ml.unet import SmallUNet

    model = SmallUNet()
    for parameter in model.parameters():
        torch.nn.init.zeros_(parameter)
    weights = tmp_path / "test.pt"
    torch.save({"state_dict": model.state_dict(), "probability_threshold": 0.6}, weights)
    monkeypatch.setenv("AGROVISION_MODEL_PATH", str(weights))
    response = request(inputs, "model")
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["summary"]["threshold"] == 0.6
    assert result["summary"]["low_ndvi_percent"] == 0
    assert result["zones"]["features"] == []
