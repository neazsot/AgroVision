"""Standalone processing without HTTP or model weights."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from PIL import Image

from src.ml.predict import predict


def calculate_local(image, geometry, model=None):
    with TemporaryDirectory() as folder:
        root = Path(folder)
        photo, field, out = root / "input.tif", root / "field.json", root / "out"
        photo.write_bytes(image)
        field.write_text(json.dumps(geometry))
        try:
            summary = predict(photo, field, model, out)
        except rasterio.errors.RasterioError as exc:
            raise ValueError("Проверьте GeoTIFF и его проекцию.") from exc
        with rasterio.open(out / "mask.tif") as src:
            mask = src.read(1)
        rgb = np.full((*mask.shape, 3), [232, 237, 234], dtype=np.uint8)
        rgb[mask == 0] = [32, 112, 80]
        rgb[mask == 1] = [243, 133, 45]
        preview = Image.fromarray(rgb)
        factor = 640 / max(preview.size)
        size = tuple(max(1, round(n * factor)) for n in preview.size)
        return {
            "summary": summary,
            "zones": json.loads((out / "zones.geojson").read_text()),
            "preview": preview.resize(size, Image.Resampling.NEAREST),
            "ndvi": (out / "ndvi.tif").read_bytes(),
        }
