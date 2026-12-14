import json
import os
from pathlib import Path

import folium
import requests
import streamlit as st
from streamlit_folium import st_folium

from src.geo.field import field_geometry

ROOT = Path(__file__).resolve().parents[1]
API_URL = os.environ.get("AGROVISION_API_URL", "http://127.0.0.1:8000").rstrip("/")


def calculate(image, field, method):
    response = requests.post(
        f"{API_URL}/predict",
        files={"image": ("image.tif", image), "field": ("field.geojson", field)},
        data={"method": method},
        timeout=(5, 120),
    )
    if not response.ok:
        try:
            detail = response.json().get("detail")
        except ValueError:
            detail = None
        raise ValueError(detail if isinstance(detail, str) else f"Ошибка API (HTTP {response.status_code}).")
    return response.json()


def show_result(geometry, result):
    summary, zones = result["summary"], result["zones"]
    valid, area, percent = st.columns(3)
    valid.metric("Пригодная площадь", f"{summary['valid_area_ha']:.2f} га")
    area.metric("Площадь зон", f"{summary['low_ndvi_area_ha']:.2f} га")
    share = summary["low_ndvi_percent"]
    percent.metric("Доля от пригодной площади", "—" if share is None else f"{share:.2f}%")

    if share is None:
        st.info("Внутри поля нет пригодных пикселей.")
    elif not zones["features"]:
        st.info("Зоны относительно низкого NDVI не обнаружены.")

    map_view = folium.Map()
    boundary = folium.GeoJson(
        geometry, name="Граница поля",
        style_function=lambda _: {"color": "#175b9e", "weight": 3, "fillOpacity": 0.05},
    ).add_to(map_view)
    if zones["features"]:
        folium.GeoJson(
            zones, name="Зоны относительно низкого NDVI",
            style_function=lambda _: {"color": "#9d3e12", "fillColor": "#f58232", "fillOpacity": 0.64},
        ).add_to(map_view)
    folium.LayerControl().add_to(map_view)
    map_view.fit_bounds(boundary.get_bounds())
    st_folium(map_view, height=510, use_container_width=True, returned_objects=[], key="result-map")

    st.caption("Зоны относительно низкого NDVI внутри выбранного поля. Для определения причины нужны дополнительные наблюдения.")
    zones_column, summary_column = st.columns(2)
    zones_column.download_button("Скачать GeoJSON", json.dumps(zones), "zones.geojson", "application/geo+json")
    summary_column.download_button("Скачать сводку JSON", json.dumps(summary, indent=2), "summary.json", "application/json")


st.set_page_config(page_title="AgroVision", layout="wide")
st.title("AgroVision")
source = st.radio("Источник", ["Готовый пример", "Свои файлы"], horizontal=True)
if source == "Свои файлы":
    image = st.file_uploader("Снимок GeoTIFF (B4, B8)", type=["tif", "tiff"])
    field = st.file_uploader("Граница поля WGS84", type=["geojson", "json"])
else:
    st.caption("Флеволанд · 15 июня 2025")
    image = ROOT / "data/example/image.tif"
    field = ROOT / "data/example/field.geojson"

methods = {"Пороговый метод": "baseline", "U-Net": "model"}
label = st.radio("Метод", list(methods), horizontal=True)
selection = (source, methods[label], getattr(image, "file_id", None), getattr(field, "file_id", None))
if st.button("Рассчитать", type="primary", disabled=image is None or field is None):
    st.session_state.pop("prediction", None)
    try:
        with st.spinner("Расчёт зон…"):
            image_bytes = image.read_bytes() if isinstance(image, Path) else image.getvalue()
            field_bytes = field.read_bytes() if isinstance(field, Path) else field.getvalue()
            result = calculate(image_bytes, field_bytes, methods[label])
            geometry = field_geometry(json.loads(field_bytes.decode("utf-8-sig")))
            st.session_state.prediction = (selection, geometry, result)
    except FileNotFoundError:
        st.error("Файлы готового примера отсутствуют. Получите демонстрационные данные или загрузите свои файлы.")
    except requests.RequestException:
        st.error("API недоступен или не ответил вовремя. Повторите расчёт после проверки сервиса.")
    except ValueError as exc:
        st.error(str(exc))

prediction = st.session_state.get("prediction")
if prediction and prediction[0] == selection:
    show_result(*prediction[1:])
