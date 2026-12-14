"""Пакетный запуск predict по списку полей в JSON."""
import argparse
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory

from src.ml.predict import predict


def run_batch(manifest, output_dir, model_path=None):
    manifest = Path(manifest)
    output_dir = Path(output_dir)
    if output_dir.exists():
        raise FileExistsError(output_dir)
    jobs = json.loads(manifest.read_text(encoding="utf-8"))
    if not isinstance(jobs, list) or not jobs:
        raise ValueError("Ожидается непустой список заданий")
    seen = set()
    rows = []
    output_dir.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir.parent) as temp:
        result = Path(temp) / "batch"
        result.mkdir()
        for index, job in enumerate(jobs, 1):
            if not isinstance(job, dict) or not all(
                isinstance(job.get(key), str) and job[key].strip()
                for key in ("id", "image", "field")
            ):
                raise ValueError(f"Задание {index}: нужны строки id, image и field")
            if job["id"] in seen:
                raise ValueError(f"Повтор id: {job['id']}")
            seen.add(job["id"])
            subdir = f"{index:04d}"
            try:
                summary = predict(manifest.parent / job["image"], manifest.parent / job["field"],
                                  model_path, result / subdir)
            except Exception as exc:
                raise RuntimeError(f"Ошибка при обработке {job['id']}: {exc}") from exc
            rows.append({"id": job["id"], "directory": subdir, **summary})
        with (result / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        result.rename(output_dir)
    return output_dir / "summary.csv"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--model", type=Path, help="Файл весов U-Net. По умолчанию — baseline.")
    args = parser.parse_args()
    print(run_batch(args.manifest, args.output_dir, args.model))
