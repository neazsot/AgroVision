"""Local training and checkpoint selection."""
import importlib.util
import json
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from tempfile import TemporaryDirectory

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models/local"


def ensure_torch():
    if importlib.util.find_spec("torch") is None:
        cmd = [sys.executable, "-m", "pip", "install", "torch==2.8.0"]
        if sys.platform != "darwin":
            cmd.extend(["--index-url", "https://download.pytorch.org/whl/cpu"])
        with st.spinner("Установка PyTorch для CPU. Первый запуск может занять несколько минут…"):
            subprocess.run(cmd, check=True)
            importlib.invalidate_caches()


def fit(dataset, epochs):
    fields = json.loads((dataset / "manifest.json").read_bytes())["fields"]
    seen = set()
    for field in fields:
        if field["id"] in seen:
            raise ValueError("Повтор идентификатора поля.")
        seen.add(field["id"])
        for tile in field["tiles"]:
            path = (dataset / tile["path"]).resolve()
            if not path.is_relative_to(dataset.resolve()) or path.suffix != ".npz" or not path.is_file():
                raise ValueError(f"Проверьте путь тайла {tile['path']}")
    for split in ("train", "validation", "test"):
        if not any(f["split"] == split and f["tiles"] for f in fields):
            raise ValueError(f"Нет данных в выборке {split}")
    ensure_torch()
    from src.ml.train import train

    config = json.loads((ROOT / "configs/unet-weighted.json").read_text())
    config["epochs"] = epochs
    bar = st.progress(0)

    def update(epoch, stats):
        bar.progress(epoch / epochs, text=f"Эпоха {epoch}/{epochs} · Dice на валидации {stats['validation_dice']:.3f}")

    MODELS.mkdir(parents=True, exist_ok=True)
    name = datetime.now().strftime("%Y-%m-%d_%H-%M-%S-%f") + "_" + dataset.name
    with TemporaryDirectory(dir=MODELS) as tmp:
        output = Path(tmp) / "result"
        output.mkdir()
        report = train(dataset, output, config, progress=update)
        output.rename(MODELS / name)
    return name, report


def training_page():
    st.subheader("Обучение U-Net на CPU")
    st.caption("Модель учится выделять зоны низкого NDVI по маскам AgroVision. При первом запуске PyTorch загрузится из интернета.")
    choices = sorted(p.parent.name for p in (ROOT / "data").glob("*/manifest.json"))
    if not choices:
        st.warning("Поместите папку датасета с manifest.json в data и обновите страницу.")
        return
    dataset = st.selectbox("Датасет из папки data", choices)
    epochs = st.number_input("Количество эпох", 1, 200, 20)
    if st.button("Обучить модель", type="primary"):
        try:
            st.session_state.last_run = fit(ROOT / "data" / dataset, epochs)
        except (OSError, ValueError, RuntimeError, KeyError, TypeError, subprocess.CalledProcessError) as exc:
            st.error(f"Обучение не завершено. Проверьте датасет и установку PyTorch. {exc}")
            return
    if "last_run" in st.session_state:
        name, report = st.session_state.last_run
        st.success(f"Сохранено в models/local/{name}. В разделе «Анализ» выберите U-Net.")
        st.write(f"Лучшая эпоха {report['best_epoch']} · Dice на тесте {report['test']['dice']:.3f} · IoU {report['test']['iou']:.3f}")
        st.line_chart(report["history"], x="epoch", y="validation_dice")
        for file in ("unet.pt", "metrics.json"):
            st.download_button(f"Скачать {file}", (MODELS / name / file).read_bytes(), file)
