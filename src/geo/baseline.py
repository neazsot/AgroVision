"""Пороговый baseline для геопривязанного NDVI одного поля."""
import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio
from rasterio.features import shapes
from rasterio.warp import transform_geom


def classify_ndvi(ndvi, quantile):
    ndvi = np.ma.asarray(ndvi)
    valid = ~np.ma.getmaskarray(ndvi) & np.isfinite(ndvi.data)
    values = ndvi.data[valid].astype(np.float64)
    threshold = float(np.quantile(values, quantile)) if values.size else None
    mask = np.full(valid.shape, 255, dtype=np.uint8)
    if values.size:
        mask[valid] = values < threshold
    return mask, threshold


def run_baseline(ndvi_path, output_dir, quantile):
    if not 0 < quantile < 1:
        raise ValueError("Квантиль должен находиться между 0 и 1")
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(f"Выберите новый каталог для результатов: {output_dir}")
    with rasterio.open(ndvi_path) as src:
        if src.count != 1 or not src.crs or not src.crs.is_projected:
            raise ValueError("Нужен одноканальный NDVI в проекции для расчёта площадей")
        ndvi = src.read(1, masked=True)
        transform = src.transform
        crs = src.crs
    mask, threshold = classify_ndvi(ndvi, quantile)
    metadata = {"method": "baseline", "model_version": None, "quantile": quantile,
                "threshold": threshold}
    return write_zones(mask, transform, crs, output_dir, metadata)


def write_zones(mask, transform, crs, output_dir, metadata):
    """Сохранить растровую маску, полигоны и сводку в новом каталоге."""
    pixel_ha = abs(transform.determinant) * crs.linear_units_factor[1] ** 2 / 10000
    valid_count = int(np.count_nonzero(mask != 255))
    low = mask == 1
    count = int(low.sum())
    summary = {
        **metadata, "valid_area_ha": valid_count * pixel_ha,
        "low_ndvi_area_ha": count * pixel_ha,
        "low_ndvi_percent": 100 * count / valid_count if valid_count else None,
    }
    features = [
        {"type": "Feature", "properties": {}, "geometry": transform_geom(crs, "EPSG:4326", geom)}
        for geom, _ in shapes(mask, mask=low, transform=transform)
    ]
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        result = Path(temp) / "result"
        result.mkdir()
        with rasterio.open(
            result / "mask.tif", "w", driver="GTiff", count=1, dtype="uint8",
            nodata=255, height=mask.shape[0], width=mask.shape[1],
            crs=crs, transform=transform,
        ) as dst:
            dst.write(mask, 1)
        for name, payload in [
            ("zones.geojson", {"type": "FeatureCollection", "features": features}),
            ("summary.json", summary),
        ]:
            (result / name).write_text(json.dumps(payload, indent=2, allow_nan=False) + "\n")
        result.rename(output_dir)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("ndvi", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--config", type=Path, default=Path("configs/baseline.json"))
    args = parser.parse_args()
    config = json.loads(args.config.read_text())
    print(json.dumps(run_baseline(args.ndvi, args.output_dir, config["quantile"]), indent=2))
