"""Интерфейс расчёта зон для одного поля."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.mask import mask
from rasterio.warp import transform_geom

from src.geo.baseline import run_baseline, write_zones
from src.geo.ndvi import calculate_ndvi


def predict(image_path, field_path, model_path, output_dir):
    """Рассчитать зоны методом baseline (None) или U-Net (путь к весам)."""
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(destination)
    field = json.loads(Path(field_path).read_text(encoding="utf-8"))
    if field.get("type") == "FeatureCollection":
        if len(field["features"]) != 1:
            raise ValueError("Ожидается одно поле")
        field = field["features"][0]
    geometry = field.get("geometry", field)
    if not geometry or geometry.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Ожидается граница поля Polygon или MultiPolygon")

    with rasterio.open(image_path) as src:
        if src.driver != "GTiff" or src.count != 2 or not src.crs or not src.crs.is_projected:
            raise ValueError("Ожидается двухканальный GeoTIFF в проекции поля")
        crs = src.crs
        if not np.allclose(np.array(src.res) * crs.linear_units_factor[1], 10):
            raise ValueError("Ожидается сетка 10 м")
        polygon = transform_geom("EPSG:4326", crs, geometry)
        bands, transform = mask(src, [polygon], indexes=[1, 2], crop=True, filled=False)
        valid = ~np.ma.getmaskarray(bands).any(axis=0)
        red, nir = [
            raw.astype(np.float64) * scale + offset
            for raw, scale, offset in zip(bands.data, src.scales, src.offsets)
        ]
        ndvi = calculate_ndvi(red, nir, valid)

    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as temp:
        ndvi_path = Path(temp) / "ndvi.tif"
        with rasterio.open(
            ndvi_path, "w", driver="GTiff", count=1, dtype="float32", nodata=np.nan,
            width=ndvi.shape[1], height=ndvi.shape[0], transform=transform, crs=crs,
        ) as dst:
            dst.write(ndvi, 1)
        result = Path(temp) / "result"
        if model_path is None:
            config_path = Path(__file__).resolve().parents[2] / "configs" / "baseline.json"
            quantile = json.loads(config_path.read_text())["quantile"]
            summary = run_baseline(ndvi_path, result, quantile)
        else:
            from src.ml.inference import segment_field

            labels, metadata = segment_field(red, nir, np.isfinite(ndvi), model_path)
            summary = write_zones(labels, transform, crs, result, metadata)
        ndvi_path.rename(result / "ndvi.tif")
        result.rename(destination)
    return summary
