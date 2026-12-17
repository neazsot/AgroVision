"""Small, co-registered Sentinel-2 COG windows from Earth Search."""

from datetime import datetime, timedelta
from pathlib import Path
import re
import xml.etree.ElementTree as ET

import mgrs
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


BUCKET = "https://e84-earth-search-sentinel-data.s3.us-west-2.amazonaws.com"


def bucket_search(bounds, day, radius):
    """Look up STAC metadata directly in the public C1 bucket, bypassing Earth Search."""
    w, s, e, n = bounds
    lat, lon = (s + n) / 2, (w + e) / 2
    if not -80 <= lat <= 84:
        raise ValueError("Резервный поиск доступен между 80° ю. ш. и 84° с. ш.")
    tile = mgrs.MGRS().toMGRS(lat, lon, MGRSPrecision=0)
    root = f"sentinel-2-c1-l2a/{int(tile[:2])}/{tile[2]}/{tile[3:]}"
    lo, hi = day - timedelta(days=radius), day + timedelta(days=radius)
    months = {(d.year, d.month) for d in (lo, day, hi)}
    candidates = []
    for year, month in sorted(months):
        prefix = f"{root}/{year}/{month}/"
        listing = requests.get(
            BUCKET + "/",
            params={"list-type": 2, "prefix": prefix, "delimiter": "/"},
            timeout=(5, 15),
        )
        listing.raise_for_status()
        for elem in ET.fromstring(listing.content).findall(
            ".//{*}CommonPrefixes/{*}Prefix"
        ):
            folder = elem.text or ""
            match = re.fullmatch(
                re.escape(prefix) + r"(S2[A-Z]_T[A-Z0-9]+_(\d{8})T\d{6}_L2A)/", folder
            )
            if not match:
                continue
            actual = datetime.strptime(match[2], "%Y%m%d").date()
            if lo <= actual <= hi:
                candidates.append((abs((actual - day).days), folder, match[1]))
    items = []
    for _, folder, name in sorted(candidates)[:8]:
        response = requests.get(f"{BUCKET}/{folder}{name}.json", timeout=(5, 15))
        response.raise_for_status()
        item = response.json()
        if lo.isoformat() <= item["properties"]["datetime"][:10] <= hi.isoformat():
            items.append(item)
    return items


def demo_scenes(dates):
    folder = Path(__file__).resolve().parents[2] / "examples/demo"
    scenes = []
    for day in dates:
        with np.load(folder / f"{day}.npz", allow_pickle=False) as data:
            scenes.append(
                dict(
                    id=str(data["id"]),
                    date=day.isoformat(),
                    ndvi=data["ndvi"],
                    inside=data["inside"],
                )
            )
    return scenes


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
        timeout=(5, 12),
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
    backup = False
    with GATE, rasterio.Env(
        GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR",
        GDAL_HTTP_TIMEOUT="25",
        GDAL_HTTP_CONNECTTIMEOUT="8",
        GDAL_CACHEMAX=64 * 1024**2,
        GDAL_HTTP_MAX_RETRY="1",
    ):
        for day in dates:
            if not backup:
                try:
                    items = search(field.bounds, day, radius)
                except requests.RequestException:
                    backup = True
            if backup:
                try:
                    items = bucket_search(field.bounds, day, radius)
                except (requests.RequestException, ET.ParseError) as exc:
                    raise ValueError(
                        "Earth Search и резервный каталог AWS недоступны. Выберите пример с сохранёнными снимками или проверьте доступ к сети."
                    ) from exc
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
                    scene["backup"] = backup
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
