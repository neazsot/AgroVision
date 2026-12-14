from shapely.geometry import shape


def field_geometry(document):
    if document.get("type") == "FeatureCollection":
        features = document["features"]
        if not isinstance(features, list) or len(features) != 1:
            raise ValueError("Ожидается граница одного поля.")
        document = features[0]
    if document.get("type") == "Feature":
        document = document["geometry"]
    if document.get("type") not in {"Polygon", "MultiPolygon"}:
        raise ValueError("Ожидается Polygon или MultiPolygon.")
    geometry = shape(document)
    if geometry.is_empty or not geometry.is_valid:
        raise ValueError("Граница пуста или содержит некорректные кольца.")
    west, south, east, north = geometry.bounds
    if not (-180 <= west <= east <= 180 and -90 <= south <= north <= 90):
        raise ValueError("Ожидаются долгота и широта в WGS84.")
    return document
