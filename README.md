# Largentière geology viewer

A 2D and 3D web map of the Largentière district in Ardèche (France), a
historic lead-zinc-silver deposit. It combines the BRGM 1:50 000 geological
map, the mineral occurrences and old workings recorded on it, and the
public boreholes of BRGM's Banque du sous-sol, drawn underground on the
terrain.

**Live map:** https://citizenu03bb.github.io/largentiere-viewer/
(3D view: [`?view=3d`](https://citizenu03bb.github.io/largentiere-viewer/?view=3d)).

![3D view: geology draped on the terrain, boreholes below a see-through surface](docs/screenshots/3d-boreholes.webp)

| 2D map | 3D terrain |
|---|---|
| ![2D geological map around Largentière](docs/screenshots/2d-geology.webp) | ![Geology draped on the terrain in 3D](docs/screenshots/3d-terrain.webp) |

## What it shows

- **Geological formations** of the whole department, coloured with the
  BRGM legend colours; click one for its full legend text.
- **Faults and thrusts**, observed (solid) or inferred (dashed).
- **Mapped veins and mineral sites**: stratiform deposits, veins,
  occurrences, old workings and shafts, with the substances recorded on the
  map (Pb, Zn, Ag, Ba, F, …).
- **Boreholes** (342 in the district), coloured by why they were drilled:
  228 for metals, the others for water, geothermal energy, geotechnics or
  geological survey. The deepest, Balazuc 1 (1990, 1 730 m), was a deep
  scientific borehole. Each links to its record on InfoTerre.
- **3D view**: the map draped on the relief, with adjustable vertical
  exaggeration and a surface you can make see-through to show the
  boreholes beneath it. `?view=3d` opens it directly.
- **Locate me** (opt-in): a dot for your position, the formation under it,
  and others within the fix's accuracy. The browser asks for permission
  only when you press the button; the position is not stored or sent.
- **Ask the map** (optional, local): questions in English or French,
  answered from the map's own data by a local model, with the cited
  formations, boreholes and sites highlighted on the map.

## Method

`pipeline/` (Python: GeoPandas, pyogrio) prepares static files for the web
app; `uv run pytest` covers the transformations.

1. **Geology** (BD Charm-50 shapefiles, Lambert-93): simplified as a
   coverage, so neighbouring polygons keep their shared edges (no overlaps
   or slivers), with a 15 m tolerance (most edges move less than 12 m,
   about 0.2 mm at map scale), reprojected to WGS84, written with 5
   decimal places (about 1 m). Where a department reuses a legend code
   for two units, the second gets its own code. BRGM legend colours are CMYK and are
   converted to RGB. Polygon counts and areas per formation go into the
   legend file.
2. **Faults**: classified from their BRGM type as fault, thrust or
   strike-slip, and as observed or inferred. Segments shorter than the
   written precision (25 in Ardèche) are dropped.
3. **Mineral sites and veins**: the point and line symbols of the
   geological map, classified by kind, with substances parsed from their
   attributes.
4. **Boreholes**: `uv run fetch-boreholes` downloads the BSS layer of
   BRGM's WFS for the district into `data/snapshots/`, with the date it was
   retrieved. The snapshot is committed because BRGM's firewall rejects
   requests from GitHub's build servers; rerun the command to refresh it. A hole is kept when it is public and has a
   depth and a collar elevation (surveyed if available, otherwise the IGN
   elevation model; BSS's `-999` placeholder counts as missing, which leaves
   out 5 holes that have neither). Its purpose is classified from the research and use
   fields.

`web/` (React, TypeScript, Vite, deck.gl) draws GeoJSON layers over a
MapLibre basemap in 2D. In 3D it uses a deck.gl `TerrainLayer` on open
elevation tiles textured with the IGN map; the geology, faults and veins
are draped on it with the terrain extension, and boreholes are vertical
paths from collar to depth.

## Ask the map

The same engine runs in two places:

- **In the browser (the live map).** Questions never leave the visitor's
  computer. Where Chrome has its built-in model (Gemini Nano, through the
  Prompt API), the panel uses it: nothing to download or opt into, and an
  answer in about 10 s. Its plans are held to the plan's JSON schema;
  without that it often writes a schema instead of a plan. Elsewhere,
  visitors with WebGPU can opt in to a 3.7 GB download of Gemma 4 E2B,
  stored in the browser (OPFS) for later visits, which runs in a Web
  Worker. `web/src/ask/` is a TypeScript port of the Python engine. It reads
  the prompts, value lists and patterns from `spec.json`, which the Python
  engine writes (`uv run python -m geoviewer_ask.spec`; a test fails when it
  is stale). Its tests check it against the Python engine's intermediate
  results, and the evidence text comes out byte for byte
  (`cd web && npx vitest run`). Host formations and district areas come
  precomputed from the pipeline (`ask_index.json`, on the unsimplified
  polygons, so a point near a contact keeps its true host), and the Python
  engine reads the same file. See
  [docs/spike-browser-llm.md](docs/spike-browser-llm.md) for what it takes to
  fit a 6 GB GPU.
- **On a local server.** `ask/` is a small FastAPI service using Ollama
  (Gemma 4 E4B by default). When it answers on `/api` (development), the
  panel uses it instead.

![Ask the map: answer with cited formations and boreholes highlighted](docs/screenshots/ask-the-map.webp)

Each question goes through three steps:

1. **Plan.** The model (Gemma 4 E4B on the server; Gemini Nano or Gemma 4
   E2B in the browser) turns the question into filters (borehole purpose,
   substances, depth; site kind and substances; district or whole
   department) and a short legend search phrase. Its output is held to a
   JSON schema where the runtime allows it (Ollama, Chrome's Prompt API);
   Gemma in the browser gets the schema in its prompt. Explicit depth
   phrases such as "deeper than 500 m" are parsed in code, because the
   model sometimes swaps minimum and maximum. Other fields the question's
   own words settle are also fixed in code: "Ardèche" means the whole
   department, a site-kind or borehole-purpose filter is kept only when the
   question names one, a list of every allowed value means "any", and a
   question naming a substance or a rock is never refused as off-topic;
   likewise substance filters need a named substance (and keep exactly the
   substances a question names, such as "lead-zinc"), and a list of every
   borehole or site needs the question to name boreholes or sites.
   With these rules the smaller Gemma 4 E2B plans 9 of 10 test questions
   correctly, with or without the schema (`ask/scripts/compare_models.py`).
2. **Evidence.** Code runs the filters, searches the 316 legend texts
   (the server by embedding with `embeddinggemma`; the browser by keywords,
   BM25 with a small English-to-French geology glossary, so it needs no
   second model), and counts, from the
   geology polygons, which formations the matching mineral sites lie on and
   which the matching boreholes start in. Only 13 legend texts mention
   veins (*filon*) and 2 mineralisation, so these counts, not the legend wording, are what answer
   questions such as "which rocks host the lead-zinc?". A borehole's
   formation is the rock at its collar, not the rock it reached at depth,
   and the evidence and prompt say so.
3. **Answer.** The model answers from that evidence only and cites each
   fact with a tag; the engine removes any citation that was not in the
   evidence, and the app turns the rest into clickable chips. The filters
   used are shown under the answer, so a misread question is visible.

With the favourability layer built, the service can also explain it.
Questions such as "which formations rank highest, and why?" get the model's
weights and test result, plus the best-ranked formations with their share
of top-ranked cells. With a cell selected on the layer, "why does the
selected cell rank where it does?" gets that cell's score and each layer's
contribution. The service reads the same files as the app, so the numbers
match the panel. These answers cite the model and the cell as chips, and
the app always adds two fixed notes under them: the score is a hand-weighted
ranking, not a probability of ore, and its fault layer mostly measures
faults younger than the ore. The notes come from code, not from the model.

Tests use a fake model (`cd ask && uv run pytest`; `cd web && npx vitest run`).

## Limits

- **Boreholes are drawn vertical to the depth reached.** The public BSS
  layer gives no downhole survey and no rock log, even where a log exists
  on file, so there is no 3D model of the subsurface here.
- **Collar elevations** come from the BSS record or, failing that, the IGN
  model, and may not match the 30 m terrain exactly: some collars sit a
  little above or below the surface.
- **The geological map is a compilation at 1:50 000**: contacts are
  generalised, and BD Charm-50 is harmonised within a department, not
  across departments.
- **Mineral sites are the symbols on the geological map**, not a resource
  inventory.
- **Data size**: the geology of the whole department is one 8.7 MB GeoJSON
  file (1.8 MB gzipped), loaded once. Vector tiles (PMTiles) would load
  only what is on screen; at this size they were not needed.
- **Ask the map** runs on the visitor's own computer, never on a remote
  service: about 10 s per question with Chrome's built-in model, about
  20 s with Gemma on a 6 GB laptop GPU (in the browser or on the local
  server). A small model can still misread a question, which is why the
  filters are shown; it never estimates resources or grades. The map and
  the model share the GPU, so the server embeds on the CPU and unloads the
  model one minute after an answer (`ASK_KEEP_ALIVE`).
- **3D loading** depends on the elevation tile host (AWS, about 0.1–0.4 s a
  tile): the first 3D view takes about 2 s on a desktop GPU, and new
  terrain streams in as you move.

## Favourability model (experimental)

![Favourability layer: the Triassic belt shaded by rank, with the "why this cell" panel](docs/screenshots/favourability.webp)

The layer "Pb-Zn favourability (experimental)" shades the top 10% of the map
in three classes, in 2D and draped in 3D. With it on, a click on the ground
shows that 100 m cell's score, its rank and what each layer contributes.

[docs/prospectivity.md](docs/prospectivity.md) ranks 100 m cells of the
Ardèche and Gard maps for Largentière-type Pb-Zn. There are only 9
Triassic-hosted deposits in the BRGM maps of five departments, too few to
train a model. So the weights (Triassic host, basement–cover contact,
faults) were set from the deposit model and written down before scoring.
All deposits then serve as test data, against the baseline "be on the
Trias". Result: the Trias alone does most of the work. Within the Trias,
the model ranks the deposits above a random cell (AUC 0.74, 8 sites that
form about 4 independent groups), a modest signal reported with its limits.

One caveat: BRGM's description of the deposit (1977 report, read after the
first run) puts the ore control on NW-SE faults, which the 1:50 000 map
barely shows. The fault layer therefore mostly measures distance to the
large, younger NE-SW faults, so its contribution should not be read as the
ore-controlling structure.

## Run locally

The live map is built by [`.github/workflows/pages.yml`](.github/workflows/pages.yml)
on every push to `main`: pipeline tests, BRGM downloads, layers, the ask
engine's tests, then the app.
The same steps by hand:

```bash
# 1. Geology: BRGM BD Charm-50 for Ardèche (department 007), about 33 MB
mkdir -p data/raw && cd data/raw
curl -O https://infoterre.brgm.fr/telechargements/BDCharm50/GEO050K_HARM_007.zip
unzip GEO050K_HARM_007.zip -d GEO050K_HARM_007 && cd ../..

# 2. Web layers into web/public/data/ (boreholes from the committed BSS snapshot)
cd pipeline && uv run pytest -q && uv run build-layers && cd ..   # uv run fetch-boreholes refreshes the snapshot

# 3. Start the app
cd web && npm install && npm run dev

# 4. Optional: ask the map (Ollama with gemma4:e4b-it-q4_K_M and embeddinggemma)
cd ask && uv run ask-server   # listens on 127.0.0.1:8791; the app proxies /api to it

# 5. Optional: favourability layer (needs the Gard map too, department 030, in data/raw)
cd pipeline && uv run prospectivity   # writes data/derived/ and the layer into web/public/data/
```

## Data and licences

The code and documentation are under the [MIT licence](LICENSE). The data and
models below keep their own terms.

| Data | Source | Terms |
|---|---|---|
| Geology, faults, veins, mineral sites | BRGM, BD Charm-50, Ardèche (department 07; the favourability layer also uses Gard, 030), via InfoTerre; shapefiles dated 2019-10-22 | Open data. BRGM's INSPIRE metadata (record of 2025-12-03): "no conditions apply to access and use". InfoTerre's terms of use place its data under Licence Ouverte 2.0: credit BRGM and the date of last update. |
| Boreholes | BRGM, Banque du sous-sol (BSS), WFS `geoservices.brgm.fr/geologie` | Same INSPIRE statement: no conditions on access or use; reused under Licence Ouverte 2.0 with the same credit. BRGM notes the records may be incomplete or inaccurate. |
| Basemap and hillshade | © IGN, Géoplateforme (Plan IGN v2, open WMTS) | Licence Ouverte Etalab 2.0 |
| Terrain | Terrarium elevation tiles, AWS Open Data (Tilezen) | For Europe: produced using Copernicus data and information funded by the European Union, EU-DEM layers. |
| Language model, in the browser (optional) | Gemma 4 E2B (Google), ONNX export by onnx-community on Hugging Face, pinned to one commit | [Apache-2.0](https://ai.google.dev/gemma/docs/gemma_4_license). The visitor's browser downloads it from Hugging Face; this project does not redistribute it. |
| Language model, in Chrome (optional) | Gemini Nano, built into Chrome | Google's terms and [Generative AI Prohibited Use Policy](https://policies.google.com/terms/generative-ai/use-policy). Chrome downloads it, not this project. |

The derived files in `web/public/data/` (and `data/derived/`) are built
locally and are not committed; they keep the BRGM terms and attribution, and
`favourability.json` and `prospectivity.json` carry their source and licence. The app credits BRGM with the version date of the map and the date
the boreholes were retrieved. The PDF in BRGM's download (*Descriptif des cartes
géologiques*, © BRGM 2004) is not redistributed.

Two data.gouv.fr listings give these datasets as Licence Ouverte, but they were
posted by a private user, not by BRGM; BRGM's own listing of the BSS gives no
licence. The terms above rest on BRGM's metadata and InfoTerre's terms instead.
