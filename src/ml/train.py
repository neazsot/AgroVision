"""Обучение на локальном датасете AgroVision с регистрацией эксперимента."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import torch
from torch.nn.functional import binary_cross_entropy_with_logits
from torch.utils.data import DataLoader, Dataset

from src.ml.unet import SmallUNet, normalize_tile


class FieldTiles(Dataset):
    def __init__(self, folder, fields, split):
        self.items = [(folder / tile["path"], field["id"]) for field in fields
                      if field["split"] == split for tile in field["tiles"]]
        self.augment = split == "train"

    def __len__(self):
        return len(self.items)

    def __getitem__(self, index):
        path, field = self.items[index]
        with np.load(path) as tile:
            mask = torch.from_numpy(tile["mask"])
            image = normalize_tile(torch.from_numpy(tile["image"]), mask != 255)
        if self.augment:
            for axis in (-1, -2):
                if torch.rand(()) < 0.5:
                    image, mask = image.flip([axis]), mask.flip([axis])
        return image, mask, field


def scores(counts):
    tp, fp, fn, tn = map(int, counts)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn,
            "iou": tp / max(1, tp + fp + fn),
            "dice": 2 * tp / max(1, 2 * tp + fp + fn),
            "precision": tp / max(1, tp + fp), "recall": tp / max(1, tp + fn)}


@torch.inference_mode()
def evaluate(model, loader, threshold):
    model.eval()
    counts = {}
    for images, masks, fields in loader:
        predicted = model(images).sigmoid() >= threshold
        for pred, mask, field in zip(predicted, masks, fields):
            low, other = mask == 1, mask == 0
            tally = np.array([(pred & low).sum(), (pred & other).sum(),
                              (~pred & low).sum(), (~pred & other).sum()])
            counts[field] = counts.get(field, np.zeros(4, dtype=int)) + tally
    return scores(sum(counts.values())), {field: scores(c) for field, c in counts.items()}


def train(dataset, output, config, *, tracker=None, progress=None):
    torch.manual_seed(config["seed"])
    torch.use_deterministic_algorithms(True)
    torch.set_num_threads(2)
    manifest = (dataset / "manifest.json").read_bytes()
    fields = json.loads(manifest)["fields"]
    loaders = {split: DataLoader(FieldTiles(dataset, fields, split),
                                 batch_size=config["batch_size"], shuffle=split == "train")
               for split in ("train", "validation", "test")}
    model = SmallUNet()
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])
    threshold = config["probability_threshold"]
    positive_weight = float(config.get("positive_weight", 1.0))
    if not np.isfinite(positive_weight) or positive_weight <= 0:
        raise ValueError("Вес положительного класса должен быть конечным и больше нуля")
    class_weight = torch.tensor(positive_weight)
    history = []
    best_dice = -1
    if tracker:
        tracker.log_params({**config, "dataset_sha256": hashlib.sha256(manifest).hexdigest(),
                            "torch_version": str(torch.__version__), "selection": "validation_dice"})
    for epoch in range(1, config["epochs"] + 1):
        model.train()
        losses = []
        for images, masks, _ in loaders["train"]:
            valid = masks != 255
            target = masks[valid].float()
            logits = model(images)[valid]
            prob = logits.sigmoid()
            dice_loss = 1 - (2 * (prob * target).sum() + 1) / (prob.sum() + target.sum() + 1)
            loss = binary_cross_entropy_with_logits(logits, target, pos_weight=class_weight) + dice_loss
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            losses.append(loss.item())
        val, _ = evaluate(model, loaders["validation"], threshold)
        stats = {"train_loss": float(np.mean(losses)), "validation_dice": val["dice"]}
        if tracker:
            tracker.log_metrics(stats, step=epoch)
        if progress:
            progress(epoch, stats)
        history.append({"epoch": epoch, **stats})
        if val["dice"] > best_dice:
            best_epoch, best_dice = epoch, val["dice"]
            torch.save({"state_dict": model.state_dict(), "epoch": epoch,
                        "probability_threshold": threshold}, output / "unet.pt")
    model.load_state_dict(torch.load(output / "unet.pt", weights_only=True)["state_dict"])
    test, by_field = evaluate(model, loaders["test"], threshold)
    if tracker:
        tracker.log_metrics({f"test_{key}": value for key, value in test.items()})
    report = {"config": config, "best_epoch": best_epoch, "validation_dice": best_dice,
              "history": history, "test": test, "test_fields": by_field,
              "dataset_sha256": hashlib.sha256(manifest).hexdigest(),
              "mlflow_run": tracker.active_run().info.run_id if tracker else None}
    (output / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    if tracker:
        tracker.log_artifacts(str(output))
    return report



if __name__ == "__main__":
    import mlflow

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", type=Path, default=Path("data/field_dataset"))
    parser.add_argument("--output", type=Path, default=Path("models/unet-v1"))
    parser.add_argument("--config", type=Path, default=Path("configs/unet.json"))
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    args.output.parent.mkdir(exist_ok=True, parents=True)
    mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", Path("models/mlruns").resolve().as_uri()))
    mlflow.set_experiment("AgroVision")
    with TemporaryDirectory(dir=args.output.parent) as tmp, mlflow.start_run():
        result = Path(tmp) / "run"
        result.mkdir()
        report = train(args.dataset, result, json.loads(args.config.read_text()), tracker=mlflow)
        print(json.dumps({key: report[key] for key in ("best_epoch", "validation_dice", "test")}))
        result.rename(args.output)
