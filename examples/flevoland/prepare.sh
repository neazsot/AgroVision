#!/usr/bin/env bash
# Запуск из корня репозитория. Сохраняет вырезки в data/example.
set -euo pipefail
mkdir -p data/example
cd data/example
scene=S2A_T31UFU_20250615T105325_L2A
catalog=https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a
curl -fsSL "$catalog/items/$scene" -o item.json
parcel_id=brp_gewas.4f7761ad-3db9-4b4d-8b61-df062f7c44ca
curl -fsSG 'https://service.pdok.nl/rvo/brpgewaspercelen/wfs/v1_0' \
  -d 'service=WFS&version=2.0.0&request=GetFeature&typeNames=brpgewaspercelen:BrpGewas' \
  -d 'outputFormat=json&srsName=EPSG:4326&bbox=52.50,5.60,52.51,5.61,urn:ogc:def:crs:EPSG::4326&count=1000' |
  jq -e --arg id "$parcel_id" '.features[] | select(.id == $id and .properties.jaar == 2025)' > field.geojson
for band in red nir scl; do
  url=$(jq -er --arg band "$band" '.assets[$band].href' item.json)
  gdal_translate -q --config GDAL_DISABLE_READDIR_ON_OPEN EMPTY_DIR \
    -projwin_srs EPSG:4326 -projwin 5.57 52.54 5.65 52.47 "/vsicurl/$url" "$band.tif"
done
