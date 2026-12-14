#!/usr/bin/env bash
# Загрузить вырезки для эксперимента на нескольких датах, запуск из корня проекта.
set -euo pipefail
catalog=https://earth-search.aws.element84.com/v1/collections/sentinel-2-c1-l2a
for scene in S2A_T31UFU_20250612T103656_L2A S2C_T31UFU_20250630T104234_L2A S2A_T31UFU_20250702T103659_L2A; do
  dir=data/scenes/$scene
  mkdir -p "$dir"
  curl -fsSL "$catalog/items/$scene" -o "$dir/item.json"
  for band in red nir scl; do
    url=$(jq -er --arg b "$band" '.assets[$b].href' "$dir/item.json")
    gdal_translate -q --config GDAL_DISABLE_READDIR_ON_OPEN EMPTY_DIR \
      -projwin_srs EPSG:4326 -projwin 5.57 52.54 5.65 52.47 "/vsicurl/$url" "$dir/$band.tif"
  done
done
