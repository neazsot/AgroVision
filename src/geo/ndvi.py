import numpy as np


def calculate_ndvi(red, nir, valid_mask):
    """Рассчитать NDVI на общей сетке B4/B8. Маска True означает пригодный пиксель."""
    red = np.asarray(red, dtype=np.float64)
    nir = np.asarray(nir, dtype=np.float64)
    valid = np.asarray(valid_mask)
    if red.ndim != 2 or red.shape != nir.shape or red.shape != valid.shape:
        raise ValueError("B4, B8 и маска должны иметь одну двумерную форму")
    if valid.dtype != np.bool_:
        raise TypeError("Ожидается булева маска валидных пикселей")

    result = np.full(red.shape, np.nan, dtype=np.float32)
    usable = valid & np.isfinite(red) & np.isfinite(nir)
    red_values = red[usable]
    nir_values = nir[usable]
    denominator = nir_values + red_values
    result[usable] = np.divide(
        nir_values - red_values,
        denominator,
        out=np.full(denominator.shape, np.nan),
        where=denominator != 0,
    )
    return result
