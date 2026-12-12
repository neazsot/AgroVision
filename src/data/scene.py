"""Подготовка каналов Sentinel-2 на сетке одного поля."""
import numpy as np
import rasterio
from rasterio.enums import Resampling
from rasterio.features import geometry_mask, geometry_window
from rasterio.vrt import WarpedVRT
from rasterio.warp import transform_geom


def read_field(folder, item, geometry):
    with rasterio.open(folder / "red.tif") as red, rasterio.open(folder / "nir.tif") as nir:
        if (red.crs, red.transform, red.shape) != (nir.crs, nir.transform, nir.shape):
            raise ValueError("Разные сетки B4 и B8")
        polygon = transform_geom("EPSG:4326", red.crs, geometry)
        window = geometry_window(red, [polygon])
        transform = red.window_transform(window)
        bands = []
        usable = np.ones((int(window.height), int(window.width)), dtype=bool)
        for key, dataset in [("red", red), ("nir", nir)]:
            meta = item["assets"][key]["raster:bands"][0]
            raw = dataset.read(1, window=window, masked=True)
            usable &= ~np.ma.getmaskarray(raw) & (raw.data != meta["nodata"])
            bands.append(raw.data.astype(np.float64) * meta["scale"] + meta["offset"])
        inside = geometry_mask([polygon], usable.shape, transform, invert=True)
        with rasterio.open(folder / "scl.tif") as source, WarpedVRT(
            source, crs=red.crs, transform=transform, width=inside.shape[1],
            height=inside.shape[0], resampling=Resampling.nearest, nodata=0,
        ) as warped:
            scl = warped.read(1)
        clear = usable & np.isin(scl, [4, 5])
        return bands, clear, inside, scl, red.crs, transform, window
