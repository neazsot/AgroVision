"""Проверка NDVI на одном поле BRP 2025 по локальным вырезкам Sentinel-2."""
import json
from pathlib import Path

import numpy as np
import rasterio
from src.data.scene import read_field
from src.geo.ndvi import calculate_ndvi


def run(folder, field_path):
    item = json.loads((folder / "item.json").read_text())
    geometry = json.loads(field_path.read_text())["geometry"]
    bands, clear, inside, scl, crs, transform, _ = read_field(folder, item, geometry)
    with rasterio.open(
        folder / "image.tif", "w", driver="GTiff", count=2, dtype="float64",
        crs=crs, transform=transform, width=inside.shape[1],
        height=inside.shape[0], nodata=np.nan,
    ) as dst:
        for index, (band, name) in enumerate(zip(bands, ("B4", "B8")), start=1):
            dst.write(np.where(clear, band, np.nan), index)
            dst.set_band_description(index, name)
    valid = clear & inside
    ndvi = calculate_ndvi(*bands, valid)
    with rasterio.open(
        folder / "ndvi.tif", "w", driver="GTiff", count=1, dtype="float32",
        crs=crs, transform=transform, width=inside.shape[1],
        height=inside.shape[0], nodata=np.nan,
    ) as dst:
        dst.write(ndvi, 1)
    with rasterio.open(folder / "ndvi.tif") as output:
        result = output.read(1)
    expected_valid = valid & ((bands[0] + bands[1]) != 0)
    np.testing.assert_array_equal(np.isfinite(result), expected_valid)
    values = result[expected_valid]
    print(json.dumps({
        "scene": item["id"], "field_pixels": int(inside.sum()),
        "outside_pixels": int((~inside).sum()),
        "cloud_pixels_inside": int((inside & np.isin(scl, [8, 9, 10])).sum()),
        "shadow_pixels_inside": int((inside & (scl == 3)).sum()),
        "valid_pixels": values.size,
        "ndvi_min_median_max": np.quantile(values, [0, 0.5, 1]).tolist() if values.size else [],
    }, indent=2))


if __name__ == "__main__":
    run(Path("data/example"), Path("data/example/field.geojson"))
