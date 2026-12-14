import argparse
from pathlib import Path
from typing import Literal

from prefect import flow, get_run_logger

from src.ml.batch import run_batch


@flow(name="agrovision-batch")
def batch_flow(
    manifest: Path,
    output_dir: Path,
    method: Literal["baseline", "model"] = "baseline",
    weights: Path | None = None,
) -> Path:
    if method == "model" and (weights is None or not weights.is_file()):
        raise ValueError("Для model задайте существующий файл весов через --weights.")
    if method == "baseline" and weights is not None:
        raise ValueError("Для baseline файл весов не требуется.")
    summary = run_batch(manifest, output_dir, weights)
    get_run_logger().info("Сводка сохранена в %s", summary)
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Пакетный расчёт зон AgroVision.")
    parser.add_argument("manifest", type=Path)
    parser.add_argument("output_dir", type=Path)
    parser.add_argument("--method", choices=("baseline", "model"), default="baseline")
    parser.add_argument("--weights", type=Path)
    args = parser.parse_args()
    batch_flow(args.manifest, args.output_dir, args.method, args.weights)
