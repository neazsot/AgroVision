"""Подготовить непересекающиеся выборки из полей, перечисленных в конфигурации."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import rasterio

from src.data.scene import read_field
from src.geo.baseline import classify_ndvi
from src.geo.ndvi import calculate_ndvi


def build(folder, destination, config, quantile, *, parcels_path=None, skip_empty=False):
    if destination.exists():
        raise FileExistsError(destination)
    item = json.loads((folder / "item.json").read_text())
    if item["id"] != config["scene"]:
        raise ValueError("Сцена отличается от указанной в разбиении")
    parcels = json.loads((parcels_path or folder / "parcels.geojson").read_text())["features"]
    by_id = {p["id"]: p for p in parcels}
    seen = set()
    with rasterio.open(folder / "red.tif") as src:
        occupied = np.zeros(src.shape, dtype=bool)
        grid = {"crs": str(src.crs), "transform": list(src.transform)[:6]}
    manifest = {"scene": item["id"], "date": item["properties"]["datetime"],
                "quantile": quantile, "tile_size": 128, "grid": grid, "fields": []}
    destination.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=destination.parent) as tmp:
        result = Path(tmp) / "dataset"
        for split, ids in config["fields"].items():
            (result / split).mkdir(parents=True)
            for fid in ids:
                parcel = by_id[fid]
                if fid in seen or parcel["properties"]["jaar"] != 2025:
                    raise ValueError(f"Повтор поля или неверный год: {fid}")
                seen.add(fid)
                bands, clear, inside, _, _, _, window = read_field(folder, item, parcel["geometry"])
                footprint = occupied[window.toslices()]
                if np.any(footprint & inside):
                    raise ValueError(f"Пересечение полей на исходной сетке: {fid}")
                footprint |= inside
                ndvi = calculate_ndvi(*bands, clear & inside)
                mask, threshold = classify_ndvi(ndvi, quantile)
                if threshold is None:
                    if skip_empty:
                        manifest.setdefault("empty_fields", []).append(fid)
                        continue
                    raise ValueError(f"Нет валидных пикселей: {fid}")
                image = np.where(mask != 255, bands, 0).astype(np.float32)
                tiles = []
                for row in range(0, mask.shape[0], 128):
                    for col in range(0, mask.shape[1], 128):
                        patch = mask[row:row+128, col:col+128]
                        if np.all(patch == 255):
                            continue
                        height, width = patch.shape
                        target = np.full((128, 128), 255, dtype=np.uint8)
                        target[:height, :width] = patch
                        inputs = np.zeros((2, 128, 128), dtype=np.float32)
                        inputs[:, :height, :width] = image[:, row:row+height, col:col+width]
                        path = Path(split) / f"{fid}_{row}_{col}.npz"
                        np.savez_compressed(result / path, image=inputs, mask=target)
                        tiles.append({"path": str(path), "row": int(window.row_off)+row,
                                      "col": int(window.col_off)+col})
                manifest["fields"].append({
                    "id": fid, "split": split, "crop": parcel["properties"]["gewas"],
                    "threshold": threshold, "valid": int((mask != 255).sum()),
                    "low": int((mask == 1).sum()), "tiles": tiles,
                })
        (result / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        result.rename(destination)


if __name__ == "__main__":
    build(Path("data/example"), Path("data/field_dataset"),
          json.loads(Path("configs/field_dataset.json").read_text()),
          json.loads(Path("configs/baseline.json").read_text())["quantile"])
