"""Сравнить фиксированные веса на общем тесте по полям и дате."""
import hashlib
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from src.ml.train import FieldTiles, evaluate
from src.ml.unet import SmallUNet


def compare():
    dataset = Path("data/multidate")
    manifest = json.loads((dataset / "manifest.json").read_text())
    loader = DataLoader(FieldTiles(dataset, manifest["fields"], "test"), batch_size=4)
    report = {"scene": manifest["holdout_scene"], "models": {}}
    for version in ("unet-weighted-v1", "unet-multidate-v3"):
        path = Path("models") / version / "unet.pt"
        checkpoint = torch.load(path, weights_only=True, map_location="cpu")
        model = SmallUNet()
        model.load_state_dict(checkpoint["state_dict"])
        metrics, fields = evaluate(model, loader, checkpoint["probability_threshold"])
        report["models"][version] = {
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            "metrics": metrics, "fields": fields,
        }
    return report


if __name__ == "__main__":
    torch.set_num_threads(2)
    result = compare()
    path = Path("models/unet-multidate-v3/holdout-comparison.json")
    path.write_text(json.dumps(result, indent=2) + "\n")
    for version, data in result["models"].items():
        print(version, data["metrics"])
