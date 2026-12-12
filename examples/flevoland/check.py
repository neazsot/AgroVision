"""Проверка NDVI на одном поле BRP 2025 по локальным вырезкам Sentinel-2."""
import json
from pathlib import Path

import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom

from src.geo.ndvi import calculate_ndvi


def run(folder, field_path):
    item = json.loads((folder / "item.json").read_text())
    geometry = json.loads(field_path.read_text())["geometry"]
    with rasterio.open(folder / "red.tif") as red, rasterio.open(folder / "nir.tif") as nir:
        if (red.crs, red.transform, red.shape) != (nir.crs, nir.transform, nir.shape):
            raise ValueError("Разные сетки B4 и B8")
        polygon = transform_geom("EPSG:4326", red.crs, geometry)
        window = geometry_window(red, [polygon])
        transform = red.window_transform(window)
        bands = []
        usable = np.ones((int(window.height), int(window.width)), dtype=bool)
        for key, dataset in [("red", red), ("nir", nir)]:
            meta = item["assets"][key]["raster:bands"][0]
            raw = dataset.read(1, window=window, masked=True)
            usable &= ~np.ma.getmaskarray(raw) & (raw.data != meta["nodata"])
            bands.append(raw.data.astype(np.float64) * meta["scale"] + meta["offset"])
        inside = geometry_mask([polygon], usable.shape, transform, invert=True)
        with rasterio.open(folder / "scl.tif") as source, WarpedVRT(
            source, crs=red.crs, transform=transform, width=inside.shape[1],
            height=inside.shape[0], resampling=Resampling.nearest, nodata=0,
        ) as warped:
            scl = warped.read(1)
        clear = usable & np.isin(scl, [4, 5])
        with rasterio.open(
            folder / "image.tif", "w", driver="GTiff", count=2, dtype="float64",
            crs=red.crs, transform=transform, width=inside.shape[1],
            height=inside.shape[0], nodata=np.nan,
        ) as dst:
            for index, (band, name) in enumerate(zip(bands, ("B4", "B8")), start=1):
                dst.write(np.where(clear, band, np.nan), index)
                dst.set_band_description(index, name)
        valid = clear & inside
        ndvi = calculate_ndvi(*bands, valid)
        with rasterio.open(
            folder / "ndvi.tif", "w", driver="GTiff", count=1, dtype="float32",
            crs=red.crs, transform=transform, width=inside.shape[1],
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
