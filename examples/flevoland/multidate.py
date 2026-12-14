"""Собрать три обучающие даты и отдельную дату проверки на фиксированных полях."""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.data.dataset import build


def prepare():
    split = json.loads(Path("configs/field_dataset.json").read_text())
    quantile = json.loads(Path("configs/baseline.json").read_text())["quantile"]
    holdout = "S2A_T31UFU_20250702T103659_L2A"
    scenes = ["S2A_T31UFU_20250612T103656_L2A", split["scene"],
              "S2C_T31UFU_20250630T104234_L2A", holdout]
    groups = split["fields"]
    ids = [fid for fields in groups.values() for fid in fields]
    if len(set(ids)) != len(ids):
        raise ValueError("Разбиение содержит повтор поля")
    destination = Path("data/multidate")
    if destination.exists():
        raise FileExistsError(destination)
    combined = {"holdout_scene": holdout, "scenes": {}, "fields": []}
    with TemporaryDirectory(dir=destination.parent) as temp:
        result = Path(temp) / "dataset"
        for scene in scenes:
            parts = ["test"] if scene == holdout else ["train", "validation"]
            subset = {part: groups[part] for part in parts}
            folder = Path("data/example") if scene == split["scene"] else Path("data/scenes") / scene
            build(folder, result / scene, {"scene": scene, "fields": subset}, quantile,
                  parcels_path=Path("data/example/parcels.geojson"), skip_empty=True)
            data = json.loads((result / scene / "manifest.json").read_text())
            fields = data.pop("fields")
            combined["scenes"][scene] = data
            for field in fields:
                field["scene"] = scene
                for tile in field["tiles"]:
                    tile["path"] = str(Path(scene) / tile["path"])
                combined["fields"].append(field)
        for part in groups:
            present = {f["id"] for f in combined["fields"] if f["split"] == part}
            if present != set(groups[part]):
                raise ValueError(f"Недостаточно полей с данными в выборке {part}")
        (result / "manifest.json").write_text(json.dumps(combined, indent=2) + "\n")
        result.rename(destination)


if __name__ == "__main__":
    prepare()
