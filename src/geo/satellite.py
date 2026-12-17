"""Small, co-registered Sentinel-2 COG windows from Earth Search."""

from datetime import timedelta
from threading import BoundedSemaphore
from urllib.parse import urlparse

import numpy as np
import rasterio
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom
import requests
from shapely.geometry import shape

from src.geo.field import field_geometry
from src.geo.ndvi import calculate_ndvi

CATALOG = "https://earth-search.aws.element84.com/v1/search"
GATE = BoundedSemaphore(1)


def search(bounds, day, radius):
    lo, hi = day - timedelta(days=radius), day + timedelta(days=radius)
    response = requests.get(
        CATALOG,
        params={
            "collections": "sentinel-2-c1-l2a",
            "bbox": ",".join(map(str, bounds)),
            "datetime": f"{lo}T00:00:00Z/{hi}T23:59:59Z",
            "limit": 100,
        },
        timeout=(6, 25),
    )
    response.raise_for_status()
    return response.json()["features"]


def href(asset):
    url = asset["href"]
    p = urlparse(url)
    if (
        p.scheme != "https"
        or not p.hostname
        or not p.hostname.endswith(".amazonaws.com")
    ):
        raise ValueError("Неизвестный источник снимка.")
    return url


def load(item, geometry, grid=None):
    assets = item["assets"]
    if grid is None:
        with rasterio.open(href(assets["red"])) as src:
            polygon = transform_geom("EPSG:4326", src.crs, geometry)
            window = geometry_window(src, [polygon], boundless=True)
            if max(window.width, window.height) > 1024:
                raise ValueError(
                    "Выберите поле с размерами до 10 км по каждой стороне."
                )
            grid = dict(
                crs=src.crs,
                transform=src.window_transform(window),
                width=int(window.width),
                height=int(window.height),
            )
    polygon = transform_geom("EPSG:4326", grid["crs"], geometry)
    inside = geometry_mask(
        [polygon], (grid["height"], grid["width"]), grid["transform"], invert=True
    )
    valid = inside.copy()
    bands = []
    for name in ("red", "nir", "scl"):
        asset = assets[name]
        with rasterio.open(href(asset)) as src, WarpedVRT(src, **grid, nodata=0) as vrt:
            raw = vrt.read(1)
        if name == "scl":
            valid &= np.isin(raw, [4, 5])
        else:
            meta = asset["raster:bands"][0]
            valid &= raw != meta["nodata"]
            bands.append(raw.astype(float) * meta["scale"] + meta["offset"])
    ndvi = calculate_ndvi(*bands, valid)
    return (
        dict(
            id=item["id"],
            date=item["properties"]["datetime"][:10],
            ndvi=ndvi,
            inside=inside,
        ),
        grid,
    )


def fetch(document, dates, radius):
    geometry = field_geometry(document)
    field = shape(geometry)
    w, s, e, n = field.bounds
    if e - w > 1 or n - s > 0.11:
        raise ValueError("Обведите одно поле размером до 10 км.")
    scenes, grid = [], None
    with GATE, rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="25",
        GDAL_HTTP_CONNECTTIMEOUT="8",
        GDAL_CACHEMAX=64 * 1024**2,
        GDAL_HTTP_MAX_RETRY="1",
    ):
        for day in dates:
            items = search(field.bounds, day, radius)
            items = [i for i in items if shape(i["geometry"]).covers(field)]

            def rank(i):
                props = i["properties"]
                actual = day.fromisoformat(props["datetime"][:10])
                return abs((actual - day).days), props.get("eo:cloud_cover", 100)

            if not items:
                raise ValueError(
                    f"{day}: нет сцены на всё поле. Расширьте поиск или измените дату."
                )
            for item in sorted(items, key=rank)[:4]:
                scene, grid = load(item, geometry, grid)
                if np.isfinite(scene["ndvi"]).any():
                    scenes.append(scene)
                    break
            else:
                raise ValueError(
                    f"{day}: нет ясных пикселей на ближайших сценах. Выберите другую дату."
                )
    return scenes


def summarize(scenes):
    if len(scenes) == 2 and scenes[0]["date"] >= scenes[1]["date"]:
        raise ValueError(
            "Поиск дал совпадающие или обратные даты. Разнесите даты или сузьте поиск."
        )
    common = np.logical_and.reduce([np.isfinite(i["ndvi"]) for i in scenes])
    if not common.any():
        raise ValueError("Нет общих пригодных пикселей. Измените даты.")
    means = [float(i["ndvi"][common].mean()) for i in scenes]
    return common, means
