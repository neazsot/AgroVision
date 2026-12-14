import json
import logging
import os
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryDirectory
from typing import Annotated

from fastapi import FastAPI, Form, HTTPException, UploadFile
from rasterio.errors import RasterioError
from shapely.errors import GEOSException


from src.geo.field import field_geometry
from src.ml.predict import predict

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL = PROJECT / "models/unet-weighted-v1/unet.pt"
app = FastAPI(title="AgroVision")
logger = logging.getLogger(__name__)


@app.get("/health")
def health():
    return {"status": "ok"}


@app.post("/predict")
def predict_route(image: UploadFile, field: UploadFile, method: Annotated[str, Form()]):
    if method not in {"baseline", "model"}:
        raise HTTPException(422, "Выберите метод baseline или model.")

    model_path = None
    if method == "model":
        model_path = Path(os.environ.get("AGROVISION_MODEL_PATH", DEFAULT_MODEL))
        if not model_path.is_file():
            raise HTTPException(503, "Веса U-Net отсутствуют на сервере.")

    with TemporaryDirectory(prefix="agrovision-") as directory:
        root = Path(directory)
        image_path = root / "image.tif"
        field_path = root / "field.geojson"
        output = root / "result"
        for upload, path in ((image, image_path), (field, field_path)):
            with path.open("wb") as stream:
                copyfileobj(upload.file, stream)

        try:
            geometry = field_geometry(json.loads(field_path.read_text(encoding="utf-8-sig")))
            field_path.write_text(json.dumps(geometry), encoding="utf-8")
        except (ValueError, KeyError, TypeError, AttributeError, IndexError, GEOSException) as exc:
            raise HTTPException(422, "Некорректная граница. Загрузите один Polygon или MultiPolygon в WGS84.") from exc

        try:
            summary = predict(image_path, field_path, model_path, output)
        except RasterioError as exc:
            raise HTTPException(422, "Не удалось прочитать GeoTIFF или спроецировать границу поля.") from exc
        except ValueError as exc:
            if str(exc).startswith(("Ожидается", "Input shapes do not overlap raster")):
                message = str(exc) if str(exc).startswith("Ожидается") else "Поле вне покрытия снимка."
                raise HTTPException(422, message) from exc
            logger.exception("Prediction failed")
            raise HTTPException(500, "Ошибка при расчёте зон.") from exc
        zones = json.loads((output / "zones.geojson").read_text(encoding="utf-8"))
        return {"summary": summary, "zones": zones}
