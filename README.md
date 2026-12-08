# Largentière geology viewer

A web map of the BRGM 1:50 000 geological map of Ardèche (France), centred on
the Largentière district, a historic lead-zinc-silver deposit. It shows
geological formations, faults and thrusts, mapped mineralised veins, and the
mineral occurrences and old mine workings recorded on the map. A 3D view
drapes the map on the terrain and shows public boreholes as traces down to
the depth reached.

Status: milestone 2 (3D terrain and boreholes), local only.

## Layout

- `pipeline/`: Python (GeoPandas, pyogrio) turning the BRGM shapefiles into
  web layers. Reprojects Lambert-93 (EPSG:2154) to WGS84, simplifies
  geometry to about 0.2 mm at map scale (10 m), converts BRGM CMYK fills to
  RGB, classifies faults (observed or inferred; fault, thrust, strike-slip)
  and extracts substances from mineral-site attributes. Boreholes come from
  BRGM's Banque du sous-sol (BSS) WFS: kept when they have a depth and a
  collar elevation, classified by purpose (metal exploration, water, …).
- `web/`: React + TypeScript + Vite, deck.gl layers over a MapLibre basemap
  (IGN Plan IGN v2 with hillshade, open WMTS, no key). The 3D view uses
  deck.gl's TerrainLayer on open Terrarium elevation tiles, with the map
  layers draped through the terrain extension.

## Run locally

```bash
# 1. Data: BRGM BD Charm-50 for Ardèche (department 007), about 33 MB
mkdir -p data/raw && cd data/raw
curl -O https://infoterre.brgm.fr/telechargements/BDCharm50/GEO050K_HARM_007.zip
unzip GEO050K_HARM_007.zip -d GEO050K_HARM_007 && cd ../..

# 2. Boreholes from the BRGM WFS, then the web layers into web/public/data/
cd pipeline && uv run fetch-boreholes && uv run pytest -q && uv run build-layers && cd ..

# 3. Start the app
cd web && npm install && npm run dev
```

## Data and licences

- Geology: BRGM, BD Charm-50 (harmonised departmental geological maps at
  1:50 000). Listed on data.gouv.fr under Licence Ouverte v2.0; check
  BRGM's own terms before redistributing derived layers.
- Boreholes: BRGM, Banque du sous-sol (BSS), via geoservices.brgm.fr.
  The public layer has collar, depth reached and purpose, not downhole
  surveys or rock logs, so every hole is drawn vertical.
- Basemap and hillshade: © IGN, Géoplateforme.
- Terrain: Terrarium elevation tiles (AWS Open Data, originally Mapzen).

The mineral sites are the symbols drawn on the geological map, not a
resource inventory.
