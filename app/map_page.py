from datetime import date
import json
from pathlib import Path

import folium
from folium.plugins import Draw
import numpy as np
import rasterio
import requests
import streamlit as st
from shapely.geometry import shape
from streamlit_folium import st_folium

from app.report import COLORS, LABELS, preview, report
from src.geo.satellite import demo_scenes, fetch, summarize


def results(scenes, geometry, dates):
    if any(item.get("backup") for item in scenes):
        st.info("Earth Search не ответил. Снимки получены напрямую из архива AWS.")
    common, means = summarize(scenes)
    area = common.sum() / 100
    coverage = common.sum() / scenes[0]["inside"].sum()
    st.subheader("Сравнение дат" if len(means) == 2 else "Состояние поля")
    a, b, c = st.columns(3)
    a.metric("Площадь в расчёте", f"{area:.2f} га")
    b.metric("Покрытие поля", f"{coverage:.1%}")
    if len(means) == 2:
        c.metric("Изменение среднего NDVI", f"{means[1]-means[0]:+.3f}")
    else:
        c.metric("Средний NDVI", f"{means[0]:.3f}")
    if coverage < 0.7:
        st.warning("Видно менее 70% поля. Попробуйте другую дату.")
    for col, item, mean in zip(st.columns(len(means)), scenes, means):
        col.markdown(f"**{item['date']}**　 ·　 NDVI {mean:.3f}")
        col.image(preview(item, common), width=520)
        col.caption(
            f"{item['id']}  ·  Ясная площадь {np.isfinite(item['ndvi']).sum()/100:.2f} га"
        )
    blocks = "".join(
        f'<div style="border-top:10px solid rgb{color};flex:1;padding-top:5px">{label}</div>'
        for color, label in zip(COLORS, LABELS)
    )
    st.markdown(
        f'<div style="display:flex;font-size:14px">{blocks}</div>',
        unsafe_allow_html=True,
    )
    st.caption(
        "Серым отмечены исключённые пиксели. Для сравнения берём только общие ясные участки. Изменение NDVI само по себе не указывает причину."
    )
    left, right = st.columns(2)
    left.download_button(
        "Скачать отчёт PDF",
        report(scenes, common, means, shape(geometry).centroid, dates),
        "AgroVision-report.pdf",
        "application/pdf",
        type="primary",
    )
    right.download_button(
        "Скачать границу GeoJSON",
        json.dumps(geometry),
        "field.geojson",
        "application/geo+json",
    )


def map_page():
    demo = json.loads(
        (Path(__file__).parents[1] / "examples/demo/field.geojson").read_text()
    )["geometry"]
    left, right = st.columns([2, 1], gap="large")
    with right:
        st.subheader("Параметры съёмки")
        draw = st.radio(
            "Поле", ["Пример · Флеволанд", "Нарисовать на карте"], horizontal=True
        ).startswith("Нарисовать")
        compare = st.toggle("Сравнить две даты", value=True)
        dates = [
            st.date_input(
                "Дата исследования",
                date(2025, 6, 12),
                max_value=date.today(),
                format="DD.MM.YYYY",
            )
        ]
        if compare:
            dates.append(
                st.date_input(
                    "Вторая дата",
                    date(2025, 6, 30),
                    max_value=date.today(),
                    format="DD.MM.YYYY",
                )
            )
        radius = st.selectbox(
            "Поиск ближайшего снимка",
            [0, 3, 7, 14],
            format_func=lambda i: f"± {i} дн." if i else "Только выбранная дата",
        )
        st.caption(
            "Дата съёмки указана по UTC. Сравнение по индексу NDVI работает без обучения модели."
        )
    with left:
        st.subheader("Граница поля")
        if draw:
            st.caption(
                "Приблизьте поле. Выберите многоугольник слева и замкните контур на первой точке."
            )
            with st.expander("Перейти по координатам"):
                a, b = st.columns(2)
                lat = a.number_input("Широта", -80.0, 80.0, 52.502, format="%.5f")
                lon = b.number_input("Долгота", -180.0, 180.0, 5.599, format="%.5f")
        else:
            lat, lon = 52.502, 5.599
            st.caption("Озимая пшеница   ·   Нидерланды   ·   Граница RVO BRP 2025")
        m = folium.Map(
            location=[lat, lon], zoom_start=16, tiles=None, control_scale=True
        )
        folium.TileLayer("Esri.WorldImagery", name="Спутниковая подложка").add_to(m)
        folium.TileLayer("OpenStreetMap", name="Улицы", show=False).add_to(m)
        if draw:
            Draw(
                draw_options=dict(
                    polyline=False,
                    circle=False,
                    marker=False,
                    circlemarker=False,
                    polygon={"allowIntersection": False},
                ),
                edit_options={"edit": True},
            ).add_to(m)
        else:
            folium.GeoJson(
                demo,
                style_function=lambda _: dict(
                    color="#ffda54", fillOpacity=0.14, weight=3
                ),
            ).add_to(m)
        folium.LayerControl().add_to(m)
        state = st_folium(
            m,
            height=420,
            use_container_width=True,
            key=f"sat-{draw}-{lat}-{lon}",
            returned_objects=["all_drawings"],
        )
        drawings = state.get("all_drawings") or []
        geometry = (drawings[-1]["geometry"] if drawings else None) if draw else demo
        if draw and len(drawings) > 1:
            st.info("Расчёт для последнего контура.")
    saved = not draw and all(
        day in (date(2025, 6, 12), date(2025, 6, 30)) for day in dates
    )
    if saved:
        saved = right.checkbox("Использовать сохранённые снимки примера", value=True)
    token = json.dumps([geometry, list(map(str, dates)), radius, saved])
    if right.button(
        "Получить снимки",
        type="primary",
        disabled=not geometry,
        use_container_width=True,
    ):
        st.session_state.pop("sat", None)
        if compare and dates[1] <= dates[0]:
            st.error("Вторая дата должна быть позже первой.")
            return
        try:
            with st.spinner("Ищем сцены и загружаем фрагменты Sentinel-2…"):
                scenes = demo_scenes(dates) if saved else fetch(geometry, dates, radius)
                summarize(scenes)
                st.session_state.sat = (token, scenes)
        except ValueError as exc:
            st.error(str(exc))
        except (
            requests.RequestException,
            rasterio.errors.RasterioError,
            KeyError,
            OSError,
        ) as exc:
            st.error(
                "Не удалось скачать данные Sentinel-2. Для проверки выберите «Пример · Флеволанд», 12 и 30 июня 2025 года и сохранённые снимки."
            )
            print(exc)
    if st.session_state.get("sat", (None,))[0] == token:
        if saved:
            st.caption(
                "Использованы сохранённые данные Sentinel-2 для поля во Флеволанде."
            )
        results(st.session_state.sat[1], geometry, dates)
    st.caption(
        "Подложка служит для выбора поля. Данные расчёта — Copernicus Sentinel-2 L2A через Earth Search. До 10 км по каждой стороне."
    )
