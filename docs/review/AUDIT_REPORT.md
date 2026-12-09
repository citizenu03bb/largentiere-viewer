# Technical & Scientific Audit Report: `largentiere-viewer`

- **Repository**: `largentiere-viewer` (`HEAD f5c71d4e7a013ac048e50616351446de07726d40`, branch `feature/locate-me`)
- **Primary Reference Material**: `largentiere-sources.md` (the author's source notes, not in the repository)
- **Audit Mode**: Strictly read-only outside `docs/review/`; strictly offline against local datasets (`data/raw/` 5-department BD Charm-50 shapefiles, `data/snapshots/bss_largentiere.geojson`, `data/derived/`, `web/public/data/`) and localhost Ollama (`http://127.0.0.1:11434`, 12 models installed, `gemma4:e4b-it-q4_K_M` and `gemma4:e2b-it-q4_K_M` probed live)
- **Master Reproduction Runner**: `bash docs/review/run_all.sh` (from the repository root) (exit `0`, full log in `docs/review/artifacts/run_all.log`, UTC `2026-12-09T15:10:13Z` to `2026-12-09T15:20:10Z`)
- **Repository Isolation Status**: `git diff` and `git diff --cached` are completely empty; `git status --porcelain` shows only untracked `docs/review/` (and pre-existing `.claude/`); `largentiere-sources.md` is unmodified.

---

## 1. Executive Summary

`largentiere-viewer` is an unusually well-engineered and scientifically candid geospatial portfolio project. Its core architecture—a Python/GeoPandas ETL pipeline (`pipeline/`), an experimental raster prospectivity model with pre-registered tests (`prospectivity.py`, `docs/prospectivity.md`), a parity-checked Python/TypeScript "Ask the map" engine (`ask/` and `web/src/ask/`) with citation validation, and a 2D/3D MapLibre/deck.gl viewer (`web/`)—is clean, reproducible, and backed by passing unit tests across all three packages.

An adversarial, evidence-driven audit nevertheless uncovered **26 confirmed findings** (**5 High**, **11 Medium**, **10 Low**) across correctness, Python/TypeScript parity, mobile UX, geological target curation, error handling, CI supply-chain hygiene, and documentation/licensing consistency:

1. **Silent failure of key geological queries in "Ask the map" (`H1`)**: `SUBSTANCE_WORDS` omits `galen`, `blende`, `sphal`, `baryt`, `arsen`, and `antimoine` while `SUBSTANCE_NAMES` matches them (or vice versa), causing `apply_question_rules()` in both Python (`engine.py`) and TypeScript (`engine.ts`) to wipe LLM-planned substance filters to `[]` and disable `sites.include` / `boreholes.include`. Live Ollama probing (`gemma4:e4b-it-q4_K_M` and `gemma4:e2b-it-q4_K_M`) confirmed that queries for *galena*, *sphalerite*, and *blende* return empty evidence or flat refusals, while `"leading"` false-matches `"lead"` (`Pb`) and forces off-topic queries onto the map.
2. **Mobile & out-of-area regressions in `feature/locate-me` and `fitBox()` (`H2`, `H3`)**: `App.tsx:480` passes hardcoded desktop padding (`left: 390, right: 40 = 430 px`) to `WebMercatorViewport.fitBounds()`, throwing `@math.gl/web-mercator: assertion failed.` on any viewport `<= 430 px` wide. Meanwhile, `App.tsx:375` checks `distanceToBoxM(meta.bounds_wgs84, ...)`, treating `220 / 441` (`49.9%`) out-of-Ardèche points inside the rectangular bbox as inside Ardèche (auto-flying to an empty map and discarding `nearby` formations at `28` border points on a `41×41` grid).
3. **Unhandled server HTTP 500s and depth-parsing crash (`H4`)**: `POST /api/ask` returns HTTP 500 on `lat = -90.0` (`math domain error`), malformed Ollama payloads (`KeyError`), and empty/mismatched `LegendIndex.search` embeddings (`IndexError`/`ValueError`), while `apply_depth_phrases()` crashes with `ValueError` on `"500.5.5 m"` and misparses `"1,500 m"` as `1.5 m` (returning 69 boreholes under live Ollama).
4. **Target and host-rock omissions in the prospectivity pipeline (`H5`, `M5`, `M6`)**: `build.py` `parse_substances()` misses French mineral names and parenthesized lists (`5` `stratiform`/`occurrence` Pb–Zn sites missed in `007+030`, `10` `stratiform`/`occurrence` missed across all 5 departments, `41` across all `MINERAL_SITE_KINDS`), `MINERAL_SITE_KINDS` drops all `81` `Amas` (`28` Pb–Zn in `030`) and `14` `Minéralisation disséminée` sites, and `S_SURCH` (`23` `'gites stratiforme'` in `007`) is ignored. Across the 5-department Cévennes border (`n = 100` curated 1 km-deduped Pb–Zn targets), Trias-only `0.5/0.3/0.2` drops to AUC `0.78558` (`host_only = 0.56908`), whereas weighting Hettangian + Bathonian + Cambrian dolomites per BRGM (1977) recovers AUC `0.81087` (`host_only = 0.66022`), matching a 4-feature L2 Logistic Regression under Leave-One-Department-Out CV (`0.80899`) and 5 km Leave-One-Cluster-Out CV (`0.80808`).
5. **3D picking, polygon simplification overlaps, sentinel elevations, and raster quantization (`M1`–`M4`, `M7`)**: Hiding the `geology` layer in 3D mode breaks favourability cell picking (`App.tsx:421` omits `'terrain'`); non-topological `simplify(10.0)` turns `0` raw overlaps into `13,522` overlapping polygons in `geology.geojson`, leaving site `13` with `host = null` and altering `2` other sites and `5` boreholes; `boreholes.py` retains `5` unusable `collar_z = -999.0` sentinels (`3/5` geothermal holes); `build_geology` would emit duplicate `legend_code` rows on departments `012` (`282`) and `034` (`85, 111, 112`); and `evidence.png` `uint8` packing causes `241 / 553,929` (`0.0435%`) pixel class mismatches relative to `favourability.png`.

---

## 2. Baseline Verification & Master Reproduction Summary

All three package suites and all eight audit scripts in `docs/review/` were executed strictly offline via `docs/review/run_all.sh` (exit `0`).

| Check / Script | Working Directory & Command | Exit | Outcome & Key Output | Artifact(s) |
|---|---|---:|---|---|
| `pipeline/` baseline suite | `pipeline/`: `uv run --offline pytest -v` | `0` | **51 passed** in `1.01s` | `artifacts/run_all.log` |
| `ask/` baseline suite | `ask/`: `uv run --offline pytest -v` | `0` | **52 passed**, 1 Starlette deprecation warning in `1.22s` | `artifacts/run_all.log` |
| `web/` test, typecheck & build | `web/`: `npx vitest run && npx tsc -b && npm run build` | `0` | **3 test files, 35 passed** (`522ms`, `shared 23/112`); `tsc -b` clean; `vite build` (`1856` modules in `1.52s`) | `artifacts/run_all.log` |
| M1: Pipeline, Docs & CI verifier | `pipeline/`: `uv run --offline python ../docs/review/verify_pipeline_docs_ci.py` | `0` | Verified boreholes (`347/674`), `faults.geojson` (`25` `Point`), `ask_index.json`, `legend.json` (`316`), licensing & `pages.yml` | `artifacts/m1_pipeline_docs.{json,log}` |
| M2: Prospectivity recomputation | `pipeline/`: `uv run --offline python ../docs/review/recompute_prospectivity.py` | `0` | `0.0` diff vs `evidence.npz`, `prospectivity.json`, `favourability.json`; 5-dept & fault-claim reconciliation | `artifacts/m2_recompute.{json,log}` |
| M2: Prospectivity ablations | `pipeline/`: `uv run --offline python ../docs/review/ablate_prospectivity.py` | `0` | Cluster bootstrap, LOCO, sensitivity, fault/substrate/host ablations, fixed LODO/LOCO ML baselines (`114.87s`) | `artifacts/m2_ablations.{json,log}` |
| M3: Ask red-team & live Ollama | `ask/`: `uv run --offline python ../docs/review/redteam_ask_and_parity.py` | `0` | Fuzzing, `TestClient` 500s, `241` px drift, live `gemma4:e4b-it-q4_K_M` (`14` prompts) & `gemma4:e2b-it-q4_K_M` (`8` prompts) | `artifacts/m3_ask_redteam.{json,log}` |
| M3: Web parity & static audit | `.`: `node docs/review/redteam_web_parity.mjs` | `0` | `553,929` px parity, `App.tsx:421` 3D click bug, BM25 `23/112`, `toFixed`/`inRing` parity, TS engine & static checks | `artifacts/m3_web_parity.{json,log}` |
| Wave 2: Pipeline edge cases | `pipeline/`: `uv run --offline python ../docs/review/verify_wave2_additions.py` | `0` | `13,522` overlaps, site `88` `[12,231]`, `012`/`034` `CODE_LEG` dups, `BSS001ZVTY` shift, `0` invalid polys, `345,588` zero cells | `artifacts/m4_wave2_additions.{json,log}` |
| Wave 2: Ask edge cases | `ask/`: `uv run --offline python ../docs/review/verify_wave2_ask.py` | `0` | `baryte`/`arsénopyrite`/`antimoine` wipes, `leading` match, `LegendIndex` HTTP 500, `",."`, `347/347` IDs, `top_share(1.0)` | `artifacts/m4_wave2_ask.{json,log}` |
| Wave 2: Locate & `HEAD` audit | `.`: `node docs/review/verify_wave2_locate.mjs` | `0` | `220/441` bbox failure, `28` dropped `nearby`, `fitBox` crash `<= 430 px`, `13/60` misses, `347/347` & `176/176` parity, 9 `App.tsx` lines | `artifacts/m4_wave2_locate.{json,log}` |

---

## 3. Subsystem Coverage Matrix

Every technical and documentary subsystem of `largentiere-viewer` was audited and cross-checked with runnable code:

| Subsystem | Inspected Targets | Confirmed Findings | Verified-Clean Checks (with Evidence) |
|---|---|---|---|
| **1. GIS Pipeline (`pipeline/`)** | `boreholes.py`, `build.py`, `ask_index.py`, `data/raw/*` (5 depts), `bss_largentiere.geojson` | **H5**, **M2**, **M3**, **M4**, **L1**, **L2**, **L9** | `51/51` pytest pass; rebuilt `boreholes.json` & `ask_index.json` byte-match disk; `0` invalid polygons across all 5 depts before/after `simplify(10.0)` and 5-decimal GeoJSON (`gpd.clip` `1,624` features, no `TopologyException`); `0` `cmyk_to_hex` negative values; `0` duplicate `bss_id`/`reference`; `0` `"OR."`/`"FER"` purpose false positives; `0` empty/null `007` faults before `to_web` (`m1_pipeline_docs.json`, `m4_wave2_additions.json`) |
| **2. Prospectivity Model & Primary Sources** | `prospectivity.py`, `data/derived/*`, `web/public/data/{favourability,evidence}.*`, `docs/prospectivity.md`, `largentiere-sources.md` | **H5**, **M5**, **M6**, **M7** | `0.0` numerical diff against `evidence.npz`, `prospectivity.json`, `favourability.json` thresholds/quantiles/formations, `favourability.png`, `evidence.png`, and `bounds`; `007`/`030` border overlap (`0.0134 km²`) causes `0` cell diffs when reversing painter's order (`m2_recompute.json`, `m4_wave2_additions.json`) |
| **3. Ask Engine & FastAPI (`ask/`)** | `engine.py`, `favourability.py`, `mapdata.py`, `server.py`, `llm.py`, `.cache/compare.json` | **H1**, **H4**, **M5**, **M9**, **L4**, **L5** | `52/52` pytest pass (including `test_web_spec_is_current`); `httpx.ConnectError` cleanly maps to HTTP 503; `validate_citations` strips unknown `[F-999]`/`[B-FAKE]`; all `347/347` `boreholes.json` IDs match `CITATION`; `PURPOSE_WORDS` `\beau` has `0` false matches on `"beaucoup"`/`"plateau"`; live Gemma 4 E4B/E2B refused prompt injection & fake tag forging (`m3_ask_redteam.json`, `m4_wave2_ask.json`) |
| **4. Web 2D/3D, Locate Me & Browser LLM (`web/`)** | `App.tsx`, `favourability.ts`, `locate.ts`, `useGeolocation.ts`, `Ask.tsx`, `ask/{engine,legendSearch,browserAsk,chromeModel,model.worker,opfs}.ts` | **H1**, **H2**, **H3**, **M1**, **M5**, **M7**, **M8**, **M9**, **M10**, **L4**, **L5**, **L6**, **L7**, **L8** | `35/35` vitest pass (`engine.test.ts` byte-for-byte evidence parity, `locate.test.ts`, `legendSearch.test.ts`), `tsc -b` & `vite build` clean; `0` coordinate inverse drift across `553,929` on-map pixels; `0` negative `topShare` pixels on `evidence.png`; `locate.formationAt` & `browserAsk.ts` match `ask_index.json` on `347/347` boreholes and `176/176` sites (`m3_web_parity.json`, `m4_wave2_locate.json`) |
| **5. Documentation & Licensing** | `README.md`, `docs/prospectivity.md`, `docs/spike-browser-llm.md`, `pyproject.toml`s, `package.json`, `App.tsx:699-706` | **M5**, **M6**, **M10**, **M11**, **L3**, **L10** | 5-department raw/1 km-deduped test-site table (`9 / 15 / 30 / 48`) in `README.md:178-179` & `docs/prospectivity.md:19-23`, `boreholes.json` totals (`347`, `228` metals, Balazuc 1 `1,729.62 m`, `1990-10-15`), `geology.geojson` size (`8.66 MB` / `1.78 MB` gzipped), and `S_FGEOL` mtime (`2019-10-22`) match disk (`m1_pipeline_docs.json`, `m2_recompute.json`) |
| **6. CI Workflow** | `.github/workflows/pages.yml` | **M11** | `workflow_dispatch` present; explicit least-privilege `permissions` (`contents: read`, `pages: write`, `id-token: write`); `concurrency` group `pages` configured; `VITE_STATIC: "1"` & `--base` set cleanly (`pages.yml:7-16, 70-76`) |

---

## 4. Prioritized Findings

> **Strict Segregation Rule**: All findings below are confirmed and deterministically reproduced or citation-verified on `HEAD f5c71d4`. Lower-confidence, theoretical, non-reproduced, or externally gated items are isolated in **Appendix A** and excluded from the severity counts (**5 High**, **11 Medium**, **10 Low**).

### High Severity

#### [H1] `SUBSTANCE_WORDS` vs `SUBSTANCE_NAMES` regex mismatch wipes valid mineral queries (`galena`, `sphalerite`, `blende`, `baryte`, `arsénopyrite`, `antimoine`) and false-matches `"leading"`
- **Category**: Correctness / Parity (`ask/` & `web/`)
- **Locations**: `ask/src/geoviewer_ask/engine.py:77-96, 490-498`; `web/src/ask/engine.ts:36, 40, 173-181`; `web/src/ask/spec.json`
- **Technical Impact**: `apply_question_rules()` clears `substances` whenever `SUBSTANCE_WORDS` fails to match the question, *before* populating `SUBSTANCE_NAMES` matches. Because `SUBSTANCE_WORDS` omits `galen`, `blende`, `sphal`, `baryt`, `arsen`, and `antimoine` (whereas `SUBSTANCE_NAMES` matches most of them, and omits `antimoine` in both), valid English and French queries for galena, sphalerite/blende, barite, arsenopyrite, and antimony have LLM-planned `["Pb"]`/`["Zn"]`/`["Ba"]`/`["As"]`/`["Sb"]` filters wiped to `[]`, which then triggers `_unfiltered(...)` to set `include = False` and return `0` sites / `0` boreholes. Conversely, `lead` lacks `\b`, so `"What is the leading cause of flooding?"` flips `about_map` to `True` and retains `["Pb"]`.
- **Proof**:
  - Offline fuzzing (`docs/review/redteam_ask_and_parity.py`, `artifacts/m3_ask_redteam.json`): `6/10` substance queries wiped (`'Where is galena?'`, `'Où trouve-t-on de la galène ?'`, `'Where is sphalerite?'`, `'Where is blende?'`, `'Où se trouve la blende ?'`, `'Show galena occurrences near Largentière'`).
  - Live Ollama (`artifacts/m3_ask_redteam.json`, `artifacts/run_all.log`): both `gemma4:e4b-it-q4_K_M` and `gemma4:e2b-it-q4_K_M` planned `["Pb"]` for `galena_en`, had it wiped to `[]` + `holes=0, sites=0`, and told the user the evidence lacked galena; on `blende_sphal_fr`, E2B returned `"This question is not about the map"`.
  - Wave 2 Ask & TS parity (`docs/review/verify_wave2_ask.py`, `docs/review/redteam_web_parity.mjs`, `artifacts/m4_wave2_ask.json`, `artifacts/m3_web_parity.json`): `baryte` (`['Ba']->[]`), `arsenopyrite` (`['As']->[]`), and `antimoine` (`['Sb']->[]`) all wiped with `sites.include=False`; `"What is the leading cause of flooding?"` returned `about_map=True, sites_substances=['Pb']`; TS `engine.ts` identically reproduced the `galena` wipe (`[]`).

#### [H2] `feature/locate-me` treats `49.9%` of out-of-Ardèche bbox points as inside Ardèche, auto-flies to empty map, and drops `28` border `nearby` formations
- **Category**: Geospatial / UX Correctness (`web/`)
- **Locations**: `web/src/App.tsx:156-158, 375, 537, 605, 742-759`; `web/public/data/metadata.json:4-9`
- **Technical Impact**: `awayM = code === null && meta ? distanceToBoxM(meta.bounds_wgs84, fix.lon, fix.lat) : 0` (`App.tsx:375`) uses distance to Ardèche's rectangular WGS84 bounding box (`[3.8613, 44.26443, 4.88659, 45.36608]`) rather than Ardèche polygons. Consequently: (1) users in neighboring departments (Gard, Lozère, Haute-Loire, Loire, Isère, Drôme, Vaucluse) inside the rectangle get `awayM === 0`, causing `useEffect` (`App.tsx:537`) to fly to an empty map and keeping `"Centre on me"` enabled (`App.tsx:605`); (2) users within `300 m` outside the Ardèche border get `code === null, awayM === 0, nearby.length > 0`, yet `App.tsx:747-748` (`else if (here.code === null)`) short-circuits and hides `here.nearby`; (3) if `meta` is still `null` when a fix arrives (`fetch(DATA_URL.metadata)` also lacks `.catch()`), `awayM = 0` for any global coordinate (e.g. Paris), flying onto a blank map outside `BASEMAP_BOUNDS`.
- **Proof**: `node docs/review/verify_wave2_locate.mjs` (`artifacts/m4_wave2_locate.json`): on a `21×21` grid across `meta.bounds_wgs84`, **`220 / 441` (`49.9%`)** points have `formationAt === null` and `awayM === 0`; on a `41×41` grid, **`28 / 1,681`** border points have `code === null`, `awayM === 0`, and `nearby.length > 0` silently discarded.

#### [H3] `fitBox()` crashes with `@math.gl/web-mercator: assertion failed.` on mobile viewports `<= 430 px`
- **Category**: UI Stability / Responsiveness (`web/`)
- **Locations**: `web/src/App.tsx:83, 473-483, 487, 504`
- **Technical Impact**: `fitBox()` calls `new WebMercatorViewport({ width: window.innerWidth, height: window.innerHeight }).fitBounds(..., { padding: { left: PANEL_WIDTH + 30, right: 40, top: 40, bottom: 40 } })` where `PANEL_WIDTH = 360`, so horizontal padding is `430 px`. On any mobile screen `<= 430 px` wide (including `375 px`, `390 px`, `420 px`, `430 px`), `width - left - right <= 0`, throwing an uncaught `Error` inside `showAnswer()` (`App.tsx:487`, failing Ask queries with a `bbox`) and `pick()` (`App.tsx:504`, crashing `[F-...]` formation chip clicks).
- **Proof**: `node docs/review/verify_wave2_locate.mjs` (`artifacts/m4_wave2_locate.json`) invoking `@deck.gl/core`'s `WebMercatorViewport.fitBounds`: `width=1280` → `{ok: true, zoom: 13.22}`, `width=431` → `{ok: true, zoom: 3.81}`, `width=430, 420, 390, 375` → `{ok: false, error: "@math.gl/web-mercator: assertion failed."}`.

#### [H4] Unhandled exceptions in `server.py` / `engine.py` / `favourability.py` cause HTTP 500s and depth-parsing crashes (`lat=-90`, malformed LLM output, empty/mismatched embeddings, `"500.5.5 m"`, `"1,500 m"`)
- **Category**: Reliability / Input Validation (`ask/`)
- **Locations**: `ask/src/geoviewer_ask/server.py:20-23, 37-44`; `ask/src/geoviewer_ask/favourability.py:31-33, 56-60`; `ask/src/geoviewer_ask/engine.py:35-37, 272-276, 461-462`
- **Technical Impact**:
  1. `Point.lat` allows `[-90, 90]`, but `favourability.py:33` executes `math.log(math.tan(math.pi / 4 + math.radians(-90.0) / 2))` (`math.log(0.0)`), raising `ValueError: math domain error`.
  2. `server.py:41` catches only `httpx.HTTPError`, so malformed Ollama responses (`KeyError`), empty/mismatched `LegendIndex.search` embeddings (`IndexError`/`ValueError`), and depth-parse errors return **HTTP 500** instead of `502`/`400`. Zero-norm query embeddings trigger `RuntimeWarning: invalid value encountered in divide` and return HTTP 200 with `NaN`-sorted arbitrary formations.
  3. `apply_depth_phrases()` regex `_NUM = r"(\d[\d\s.,]*)"` matches `"500.5.5 m"` and crashes in `_metres()` (`ValueError`), while `.replace(",", ".")` turns English `"1,500 m"` into `1.5 m`.
- **Proof**:
  - `docs/review/redteam_ask_and_parity.py` (`artifacts/m3_ask_redteam.json`): `lat=-90.0` → HTTP `500`; malformed Ollama `KeyError` → HTTP `500`; `"Boreholes deeper than 500.5.5 m"` → `ValueError`; `"Which boreholes are deeper than 1,500 m or shallower than 50 m?"` on live `gemma4:e4b-it-q4_K_M` parsed `min_depth=1.5, max_depth=50.0` (`69` boreholes matched instead of `0`).
  - `docs/review/verify_wave2_ask.py` (`artifacts/m4_wave2_ask.json`): `LegendIndex.search` with `[]` (`empty`) and `[[1.0, 2.0]]` (`mismatch`) via `TestClient` both returned HTTP `500`.

#### [H5] Pipeline target extraction and Trias-only host scope systematically omit Cévennes-border Pb–Zn deposits
- **Category**: Scientific / Geospatial Data Completeness (`pipeline/` & `prospectivity.py`)
- **Locations**: `pipeline/src/geoviewer_pipeline/build.py:29-47, 60-82, 148-154`; `pipeline/src/geoviewer_pipeline/prospectivity.py:70-81, 174-184`
- **Technical Impact**:
  1. `parse_substances()` misses French mineral names (`Plomb`, `Zinc`, `Baryte`, `Cuivre`), parenthesized lists (`"(Zinc-Plomb)"`), and semicolons, while accepting non-element `"Q"` (quartz, `6` sites). In `007+030`, **`5` `stratiform`/`occurrence` Pb–Zn sites** are dropped before `prospectivity.py:test_sites()` (`10` `stratiform`/`occurrence` missed across all 5 departments; `41` across all `MINERAL_SITE_KINDS`).
  2. `MINERAL_SITE_KINDS` omits `"Amas"` (`81` across 5 departments, including `2` in `007` and **`28` Pb–Zn in `030`**) and `"Minéralisation disséminée"` (`14` across `012/030/034/048`), and `build.py` ignores `S_SURCH` (`824` polygons in `007`, including `23` `'gites stratiforme'`).
  3. Cross-check against `largentiere-sources.md` (BRGM 1977, `pp. 53, 60-61, 68-69`): major Cévennes-border deposits reside in **Hettangian** dolomite (La Croix-de-Pallières, Saint-Félix-de-Pallières), **Georgian (Cambrian)** basement dolomite, and **Upper Bathonian** dolomite (Les Malines), not solely Trias. Evaluating `prospectivity.py`'s Trias-only `0.5/0.3/0.2` model against the `100` curated 5-department Pb–Zn sites drops model AUC from `0.970` to **`0.78558`** (`host_only = 0.56908`), whereas adding Hettangian + Bathonian + Cambrian dolomites raises AUC to **`0.81087`** (`host_only = 0.66022`).
- **Proof**: `docs/review/verify_pipeline_docs_ci.py` (`artifacts/m1_pipeline_docs.json`), `docs/review/recompute_prospectivity.py` (`artifacts/m2_recompute.json`: curated 5-dept targets jump `48 -> 100` 1 km-deduped), `docs/review/ablate_prospectivity.py` (`artifacts/m2_ablations.json` `part3b_expanded_hosts`).

---

### Medium Severity

#### [M1] 3D `TerrainLayer` click predicate ignores `'terrain'`, breaking favourability cell picking when `geology` is hidden
- **Category**: Engineering / UI Bug (`web/`)
- **Locations**: `web/src/App.tsx:347-361, 421-426`
- **Technical Impact**: Line `421` sets `const onGround = !info.layer || !info.object || info.layer.id === 'geology';`. When the user is in 3D mode (`TerrainLayer` active with `id: 'terrain'`) and toggles off the `geology` layer while keeping `favourability` visible, clicking the terrain yields `info.layer.id === 'terrain'` and a truthy `info.object`, evaluating `onGround === false` and silently dropping cell selection.
- **Proof**: `node docs/review/redteam_web_parity.mjs` (`artifacts/m3_web_parity.json` `app_3d_ground_click`: verified exact line `App.tsx:421`; `3d_geology_hidden_terrain_click` returned `actual=false` vs `expected=true`).

#### [M2] Non-topological `simplify(10.0)` creates `13,522` overlapping polygons in `geology.geojson`, leaving site `13` unhosted and flipping `2` sites + `5` boreholes
- **Category**: Geospatial / Data Integrity (`pipeline/`)
- **Locations**: `pipeline/src/geoviewer_pipeline/build.py:168`; `pipeline/src/geoviewer_pipeline/ask_index.py:39`; `pipeline/src/geoviewer_pipeline/boreholes.py:94-95`
- **Technical Impact**: `simplify(10.0, preserve_topology=True)` preserves single-polygon validity but does not preserve shared arcs between adjacent polygons. On `007` `S_FGEOL` (`0` raw overlaps), it creates **`13,523`** overlapping pairs in EPSG:2154 and **`13,522`** in `web/public/data/geology.geojson`, alongside sub-metre sliver gaps. As a result: (1) site `13` (`[3.96335, 44.64156]`) falls `0.1088 m` outside simplified `Myl` (`318`) and gets `host = null` in `ask_index.json` (while sitting inside unsimplified `Fz` `16`); (2) site `88` falls inside both `12` and `231` in `geology.geojson` (`ask_index.py:39` picks `12` by row order vs unsimplified `231`), and site `14` shifts `285 -> 310`; (3) `5` boreholes shift host (`BSS001ZVTY` `16 -> 20` specifically due to `boreholes.py:94-95` 6-decimal rounding across the simplified boundary; `BSS002AQSR`, `BSS002AREN`, `BSS002ARFS`, `BSS002ARNL`).
- **Proof**: `docs/review/verify_pipeline_docs_ci.py` (`artifacts/m1_pipeline_docs.json`) and `docs/review/verify_wave2_additions.py` (`artifacts/m4_wave2_additions.json`).

#### [M3] `boreholes.py` retains `5` `-999.0` sentinel collar elevations (`zsol == "-999"`), corrupting 3D traces for `3/5` geothermal holes
- **Category**: Geospatial / Data Hygiene (`pipeline/`)
- **Locations**: `pipeline/src/geoviewer_pipeline/boreholes.py:53-59, 81-87`; `web/src/App.tsx:209-210, 824`
- **Technical Impact**: `_number("-999")` returns `-999.0` without filtering missing-value sentinels, bypassing `z_bdalti` fallback and placing `5` boreholes (`BSS004BDUV`, `BSS003KCWW`, `BSS003KCXM`, `BSS003KCXQ`, `BSS004AWYA`) roughly 1 km below sea level (`"a collar at -999 m"` in `SelectionPanel` and `PathLayer` 3D traces). Three of the five geothermal boreholes in the dataset (`Lablachère`, `90 m` depth) are affected.
- **Proof**: `docs/review/verify_pipeline_docs_ci.py` (`artifacts/m1_pipeline_docs.json["boreholes"]["negative_or_sentinel_collar_kept"]`).

#### [M4] `build_geology` assumes `CODE_LEG` uniqueness, producing duplicate `legend_code` keys on departments `012` and `034`
- **Category**: Schema / Multi-Department Portability (`pipeline/`)
- **Locations**: `pipeline/src/geoviewer_pipeline/build.py:124-137`
- **Technical Impact**: `build_geology()` groups by `["legend_code", "notation", "description", "color"]`. While `007`, `030`, and `048` have `1:1` `CODE_LEG -> (NOTATION, DESCR)`, `012` has duplicate `CODE_LEG = 282` (`ñBtû` vs `o1-2`) and `034` has duplicate `CODE_LEG`s `85` (`pâ` `#80bfe6`, `C_FOND=50` vs `L` `#ffffe6`, `C_FOND=0`), `111` (`m3-4lu` vs `m4-5gr`), and `112` (`m3-4Ar` vs `m4-5as`). Running `uv run build-layers --dept 012` or `034` would emit colliding `legend_code` keys in `legend.json` (`new Map(...)` silently overwrites).
- **Proof**: `docs/review/verify_wave2_additions.py` (`artifacts/m4_wave2_additions.json["geology_overlaps_and_validity"]["code_leg_duplicates_by_dept"]`); `#80bfe6`/`#ffffe6` verified directly from `data/raw/GEO050K_HARM_034/GEO050K_HARM_034_S_FGEOL_2154.shp`.

#### [M5] `favourability.json`, `App.tsx`, and `ask` report `9` deposits for `within_trias_auc = 0.74` (computed on `8`), and `030` `t5-6` off-raster cell drives Set A's headline gain
- **Category**: Scientific / Documentation Consistency (`prospectivity.py`, `web/`, `ask/`)
- **Locations**: `pipeline/src/geoviewer_pipeline/prospectivity.py:122-126, 334-338`; `web/public/data/favourability.json`; `web/src/App.tsx:662-663`; `ask/src/geoviewer_ask/engine.py:323-324`; `web/src/ask/engine.ts:247-248`
- **Technical Impact**: `prospectivity.py:335` writes `report["tests"]["A_on_trias"]["sites"]` (`9`) as `"sites_on_trias"` in `favourability.json`, whereas `within_trias_auc` (`0.74209`, 90% CI `[0.6126, 0.8602]`) is computed on `post_hoc.sites_in_trias_cells = 8`. While `README.md:184` and `docs/prospectivity.md:102` accurately state `8 sites`, `App.tsx:662-663` and both Ask engines (`engine.py:323`, `engine.ts:247`) tell users that `"the 9 known deposits"` rank at AUC `0.74`. Simultaneously, the single off-raster Gard site (`030` `t5-6` at `(745111.3, 6306649.1)`, `d_trias = 0.0 m`, rasterized as `cover`) drives nearly the entire Set A gain (`+0.04285 -> +0.00652` when excluded, or `+0.00440` under `all_touched=True` Trias-priority).
- **Proof**: `docs/review/recompute_prospectivity.py` (`artifacts/m2_recompute.json`), `docs/review/ablate_prospectivity.py` (`artifacts/m2_ablations.json`), `docs/review/verify_wave2_ask.py` (`artifacts/m4_wave2_ask.json`).

#### [M6] Prospectivity uncertainty under spatial clustering, fault/substrate contradictions with `largentiere-sources.md`, and `"6 km NW-SE"` figure mismatch
- **Category**: Scientific / Statistical Rigor (`prospectivity.py`, `docs/prospectivity.md`)
- **Locations**: `pipeline/src/geoviewer_pipeline/prospectivity.py:40-43, 199-212`; `docs/prospectivity.md:40-72, 81-84, 102-112`
- **Technical Impact**:
  1. `compare()` uses i.i.d. site bootstrap (`n=8..14`). Under 5 km single-linkage spatial clustering, Set A (`9` sites) collapses to `5` clusters (`[1,4,1,1,2]`), `within_trias_auc` (`8` sites) collapses to `4` clusters (`[1,4,1,2]`, `p(<=0.5)=0.0036`), and Set B (`14` sites) collapses to `8` clusters, widening Set B's 90% CI from `[0.0991, 0.2998]` to `[0.0697, 0.3619]`.
  2. `largentiere-sources.md` (BRGM 1977, `pp. 54-55`) states NW–SE faults controlled Triassic channels and ore healed by end-Trias while NE–SW faults are mostly post-Bathonian, and upper-bundle ore localizes at **structural intersections**; moreover, `Permo-Carboniferous` fracture cements/S source (`Aquilina et al. 2011`) differ from crystalline horsts. Ablating `007+030` shows `inferred_only` faults are anti-predictive within Trias (`within_faults = 0.33307`, `within_model = 0.51584`) vs `observed_only` (`0.65914`, `within_model = 0.75527`), and `crystalline_only` basement contact (`0.73879`) outperforms `perm_carb_only` (`0.59337`).
  3. `docs/prospectivity.md:65` states `"within 5 km of the Largentière sites it has 6 km of NW-SE faults against 59 km NE-SW"`. Exact `007` `L_STRUCT` union over 5 km buffers around all 6 Ardèche Trias sites is **`38.34 km` NW–SE vs `119.74 km` NE–SW** (`6.39 km` is the *per-site mean*, skewed by Site 5 near Aubenas with `33.35 km`; the 4 core Largentière sites' 5 km union is `0.31 km` NW–SE vs `62.63 km` NE–SW). Nearest NW–SE distances `[4.689, 5.073, 5.190, 6.045] km` match `4.7–6 km` only under polyline-endpoint azimuth (segment azimuth gives `[2.124, 2.226, 2.592, 4.011] km`).
- **Proof**: `docs/review/recompute_prospectivity.py` (`artifacts/m2_recompute.json`) and `docs/review/ablate_prospectivity.py` (`artifacts/m2_ablations.json`).

#### [M7] `evidence.png` `uint8` packing creates `241` (`0.0435%`) pixel class mismatches vs `favourability.png`
- **Category**: Parity / Raster Quantization (`pipeline/`, `ask/`, `web/`)
- **Locations**: `pipeline/src/geoviewer_pipeline/prospectivity.py:227-249`; `web/src/favourability.ts:55-70`; `ask/src/geoviewer_ask/favourability.py:56-70`
- **Technical Impact**: `favourability.png` thresholds `float32` scores (`0.92586`, `0.48586`, `0.30929`), whereas `evidence.png` quantizes `contact` and `faults` to `uint8` (`round(x * 255)`), introducing up to `0.5/510 ≈ 0.00098` score drift. Across the `553,929` on-map pixels of Ardèche, **`241` pixels (`0.0435%`)** display one class colour in `favourability.png` while the "why this cell" panel (`cellAt`) and Ask engine report an adjacent class (`151` `unshaded -> Top 3–10%`, `40` `Top 3–10% -> unshaded`, `26` `Top 1–3% -> Top 1%`, `24` `Top 1% -> Top 1–3%`).
- **Proof**: `docs/review/redteam_ask_and_parity.py` (`artifacts/m3_ask_redteam.json`), `docs/review/redteam_web_parity.mjs` (`artifacts/m3_web_parity.json`), `docs/review/verify_wave2_additions.py` (`artifacts/m4_wave2_additions.json`). Both Python and TS pixel checks agree identically (`241` mismatches, `0` inverse-coordinate drift).

#### [M8] `formationsNearby()` 24-point sampling misses `13/60` (`21.7%`) formations within `300 m` accuracy radius
- **Category**: Geospatial / Accuracy (`web/`)
- **Locations**: `web/src/locate.ts:79-89`
- **Technical Impact**: `formationsNearby()` probes only 24 points on two fixed rings (`radius/2`, `radius`, every `30°`), leaving a `~155.3 m` chord gap (`77.6 m` half-chord) at `r = 300 m` (`77.6 m` chord at `r = 150 m`) and missing narrow bands `< 150 m` wide. On real field locations (`60` mineral sites in `mineral_sites.geojson` at `radius = 300 m`), **`13 / 60` (`21.7%`)** sites miss at least one adjacent formation actually present within `<= 300 m`.
- **Proof**: `node docs/review/verify_wave2_locate.mjs` (`artifacts/m4_wave2_locate.json["formationsNearby_300m_misses"]`: e.g. site `3` `(4.35885, 44.36599)` returns `[126]` and misses `[124]`; site `7` `(4.11075, 44.66319)` misses `[285, 270, 287]`).

#### [M9] Ask plan-parser, evidence-builder, citation-annotation, and UI cell-selection state bugs
- **Category**: Correctness / UX State (`ask/` & `web/`)
- **Locations**: `ask/src/geoviewer_ask/engine.py:38, 105, 192-219, 295-296, 341-378, 455, 486-487, 534-561`; `web/src/ask/engine.ts:28, 41, 105-137, 171, 267-305, 364-383, 414-434`; `web/src/App.tsx:332, 495-504, 570`
- **Technical Impact**: Multiple verified defects degrade Ask behavior identically in Python and TS:
  1. `_clean_filter()` accepts `bool` as `(int, float)` (`min_depth: True -> 1.0`) and `"boreholes": ["bad"]` raises `AttributeError` in `Plan.parse`, discarding the rest of the plan; `json.loads` accepts `NaN`/`Infinity`; greedy `FENCED_JSON = r"\{.*\}"` breaks when prose precedes a JSON fence with `{...}`.
  2. `apply_question_rules()` leaves `area="district"` when both `"Largentière"` and `"Ardèche"` appear and the LLM planned `"district"`, vs `"ardeche"` if the LLM planned `"ardeche"` (`area` asymmetry).
  3. `about_map=False` with `favourability=True` returns a refusal string while attaching `filters.favourability: true` and `2` `FAVOURABILITY_NOTES`.
  4. When `favourability=True` and `legend_query=None`, `gather()` executes `self.index.search(...)` (`1` wasted embedding call) and discards `retrieved = []`.
  5. Selecting a cell on a non-top-4 formation (`F-2` synthetic; `F-196` `l2b-3a` real) emits `[F-196]` in `[C-cell]` and adds `196` to `formations` without emitting `[F-196]`'s legend description in `Formations (cite as [F-code]):`, causing live Gemma 4 E4B to omit `[F-196]` and E2B to cite it without knowing the rock type.
  6. `validate_citations()` does not match bracketed annotations like `[F-99 (grès)]` or unbracketed `F-99`, passing them verbatim.
  7. In `App.tsx:495-504`, clicking any `[F-...]` / `[B-...]` / `[S-...]` chip inside a cell explanation overwrites `selection`, erasing the yellow `selected-cell` ring (`App.tsx:332`), clearing `cell` on follow-up questions (`App.tsx:570`), and turning `[C-cell]` into a silent no-op.
- **Proof**: `docs/review/redteam_ask_and_parity.py` (`artifacts/m3_ask_redteam.json`) and `node docs/review/redteam_web_parity.mjs` (`artifacts/m3_web_parity.json`).

#### [M10] Browser LLM supply-chain fragility (`resolve/main/` byte offsets, `q4` lock, Chromium `.move()`) and BM25 vs `embeddinggemma` divergence (`23/112`)
- **Category**: Reliability / Parity (`web/`)
- **Locations**: `web/src/ask/model.worker.ts:21-24, 102`; `web/src/ask/opfs.ts:8, 51`; `web/src/ask/legendSearch.ts:14-27`; `docs/spike-browser-llm.md:115`
- **Technical Impact**: `model.worker.ts:21-24` hardcodes byte offsets (`q`, `s`, `z`, `mul`) for `embed_tokens_q4.onnx_data` against an unpinned HuggingFace branch (`resolve/main/` at `opfs.ts:8`) and forces `dtype: 'q4'`; any upstream re-quantization or commit silently corrupts browser embeddings. `opfs.ts:51` uses Chromium-specific `FileSystemFileHandle.move()` (unsupported in Firefox/Safari OPFS). Meanwhile, browser BM25 (`legendSearch.ts`) shares only **`23/112` (`20.54%`)** top-4 formations with `embeddinggemma` (`7/28` first hits, `16/28` queries with `0/4` overlap) and returns `0` hits for `"galena"`, `"sphalerite"`, and `"Muschelkalk"` (though `legend.json` itself uses `"Trias moyen"` rather than `"Muschelkalk"`).
- **Proof**: `node docs/review/redteam_web_parity.mjs` (`artifacts/m3_web_parity.json`) and `web/src/ask/legendSearch.test.ts` (`run_all.log:233`).

#### [M11] CI supply-chain/reproducibility gaps (`.github/workflows/pages.yml`) and missing repository/package/model licenses
- **Category**: CI / Supply-Chain / Licensing (`.github/workflows/`, `README.md`, `web/`)
- **Locations**: `.github/workflows/pages.yml:4-6, 22, 24, 28, 36, 41, 44, 50, 59-60, 66, 75, 78, 90`; `web/src/App.tsx:699-706`; `pipeline/pyproject.toml`; `ask/pyproject.toml`; `web/package.json`
- **Technical Impact**:
  1. `pages.yml` runs un-checksummed `curl` downloads of BRGM BD Charm-50 zips (`line 50`), caches under static key `bdcharm50-007-030-v1` (`line 44`), uses `uv run` without `--frozen` in all `4` invocations despite committed `uv.lock` files, uses mutable `@v3`/`@v4`/`@v6` action tags instead of commit SHAs, lacks `paths`/`paths-ignore` filters (rebuilding & redeploying on docs edits), and couples `vitest` (`engine.test.ts` parity vs committed `fixtures.json`) to live upstream BRGM downloads.
  2. The repository contains **zero `LICENSE*` / `COPYING*` files**, no `"license"` metadata in `pipeline/pyproject.toml`, `ask/pyproject.toml`, or `web/package.json` (`"private": true`), no disclosure of Google Gemma Terms of Use / Chrome Gemini Nano terms in `README.md` or `Ask.tsx`, and omits `Licence Ouverte Etalab 2.0` from the IGN clause in `App.tsx:702-703` (`"Basemap and hillshade © IGN;"`).
- **Proof**: `docs/review/verify_pipeline_docs_ci.py` (`artifacts/m1_pipeline_docs.json["docs_data_licensing"]` and `["ci_workflow"]`).

---

### Low Severity

- **[L1] `faults.geojson` contains `25` collapsed `Point` geometries** (`Category`: Geospatial / Pipeline (`pipeline/`); `pipeline/src/geoviewer_pipeline/build.py:26, 163-180`): Segments of `0.001–0.115 m` in Lambert-93 collapse to identical 5-decimal WGS84 endpoints (`21` `fault/observed`, `2` `fault/inferred`, `2` `strike_slip/inferred` out of `10,495` features). *Proof*: `m1_pipeline_docs.json["build"]["faults_geojson"]`.
- **[L2] `ask_index.py` omits `3` formations from `district_area_km2` (`124` vs `127` keys)** (`Category`: Data Completeness / Pipeline (`pipeline/`); `pipeline/src/geoviewer_pipeline/ask_index.py:55-57`): Codes `23` (`0.000327 km²`), `312` (`0.004484 km²`), and `317` (`0.003468 km²`) exist in `district_bounds` and `legend.json` but fall below `v > 0.005`, causing Ask to print `"not mapped in the district"`. *Proof*: `m1_pipeline_docs.json["ask_index"]`.
- **[L3] `README.md:119-120` `"Only 13 legend texts mention mineralisation"` misstates `"filon"` count** (`Category`: Documentation Accuracy (`README.md`); `README.md:119-120`): Exactly `13` legend texts contain `"filon"`, whereas only `2` of `316` contain `"minér"` (`268`, `315`; `1` `"minéralis"` `[315]`, `1` `"minerai"` `[188]`, `0` Pb/Zn/Ag/Ba/F terms). *Proof*: `m1_pipeline_docs.json["docs_data_licensing"]["legend_audit"]`.
- **[L4] `topShare(1.0)` returns `-0.001` in both Python and TS; `App.tsx:850` `toFixed(1)` vs `engine.ts:235` `pyFixed(1)` midpoint divergence** (`Category`: Parity / Numerical Edge Cases (`ask/` & `web/`); `ask/src/geoviewer_ask/favourability.py:51-54`, `web/src/favourability.ts:49-53`, `web/src/App.tsx:850`, `web/src/ask/engine.ts:235`): `topShare(1.0)` returns `-0.0009999999999998899` because `below` increments past `quantiles.length - 1` when `score > quantiles[-1]` (`0/553,929` pixels trigger it on `evidence.png` since max quantized score `0.989412 < 0.99`). Similarly, `toFixed(1)` diverges from `pyFixed(1)` on `3/6` binary `.25/.75` halves (`0.25, 1.25, 2.25`), though `0/512` `uint8` steps hit exact decimal midpoints under `3000 m` / `1000 m` reaches. *Proof*: `m4_wave2_ask.json`, `m3_web_parity.json`.
- **[L5] `validate_citations()` leaves `",."` punctuation artifact after stripping invalid citations** (`Category`: Formatting / Citation Post-Processing (`ask/` & `web/`); `ask/src/geoviewer_ask/engine.py:559-560`, `web/src/ask/engine.ts:380-381`): Stripping a dropped tag before `,` or `.` produces `",."` (observed in `ask/.cache/compare.json`). *Proof*: `m4_wave2_ask.json["citations_and_boreholes"]`.
- **[L6] Python Shapely `.contains()` vs JS `inRing` boundary divergence** (`Category`: Parity / Geometry (`ask/` & `web/`); `web/src/ask/browserAsk.ts:58-76`, `web/src/locate.ts:30-50`): Across `100` tested polygons, JS `inRing` returns `true` on `20/100` vertices and `38/100` edge midpoints where Shapely `.contains()` is always `false` (`0/347` boreholes and `0/176` sites affected). *Proof*: `m3_web_parity.json["polygon_parity"]`, `m4_wave2_locate.json`.
- **[L7] Browser-LLM & UI lifecycle edge cases** (`Category`: Resource Lifecycle / UI Edge Cases (`web/`); `web/src/ask/chromeModel.ts:57-61`; `web/src/Ask.tsx:145-151, 256, 329-330, 361-370`; `web/src/App.tsx:351`; `web/src/ask/browserAsk.ts:95`): `ChromeModel.load` leaks a sibling session if one of the two parallel `lm.create()` calls rejects (`Ask.tsx:150` drops `chrome.current` without `dispose()`); `TerrainLayer` passes unbounded `PLAN_IGN`; `Ask.tsx:256` hardcodes `favourability = true` in browser mode; `Ask.tsx` textarea has no `maxLength`; `Ask.tsx:329-330` returns `null` for unknown borehole chips vs fallback label for sites; `browserAsk.ts:95` fetches/parses `geology.geojson` (`8.66 MB`) a second time before `plan` whenever a cell is selected. *Proof*: `m3_web_parity.json["ts_engine_and_static"]["static_checks"]` (`Ask.tsx:256`, `Ask.tsx:361-370` no `maxLength`, `Ask.tsx:329-330` `if (!hole) return null;`, `browserAsk.ts:95` eager `formationAt(...)` fetch); and **direct source inspection** for `chromeModel.ts:60` (`await Promise.all(systems.map((s, i) => this.base(s, i === 0 ? monitor : undefined)));`), `Ask.tsx:145-150` (`const m = (chrome.current ??= new ChromeModel());` / `chrome.current = null;` without `.dispose()`), and `App.tsx:351` (`texture: PLAN_IGN,`).
- **[L8] Minor `locate.ts` / `LocationPanel` gaps** (`Category`: UX / Maintainability & Test Coverage (`web/`); `web/src/App.tsx:744`; `web/src/locate.ts:30-50`; `web/src/locate.test.ts:5-24`): `LocationPanel` displays `"about 0.0 km"` for `0 < awayM < 50 m`; `locate.ts` duplicates `browserAsk.ts`'s `inRing`/`formationAt`; `locate.test.ts` tests only synthetic squares. *Proof*: **direct source inspection** of `App.tsx:744` (`km < 10 ? km.toFixed(1) : ...`), `locate.ts:30-50` vs `browserAsk.ts:58-76` (`function inRing(...)` / `formationAt(...)`), and `locate.test.ts:5-24` (`const square = (x0: number, y0: number, x1: number, y1) => ...`); parity of `formationAt` verified in `m4_wave2_locate.json["formationAt_parity"]` (`347/347` boreholes, `176/176` sites).
- **[L9] Borehole WFS geometry rounding & `BSS002ARLV` inclination** (`Category`: Geospatial / Metadata Completeness (`pipeline/`); `pipeline/src/geoviewer_pipeline/boreholes.py:94-95, 106`; `data/snapshots/bss_largentiere.geojson`): `637/674` raw WFS features (`323/347` kept) differ slightly between `properties` floats and 5-decimal GeoJSON geometry (`<= 5.48e-6` deg, `~0.6 m`), `3` kept borehole pairs share 6-decimal `(lon, lat)` (`BSS001ZVUP`/`UR`, `BSS002ARET`/`EU`, `BSS002ARFJ`/`FK`), and `BSS002ARLV` (`SONDAGE-INCLINE`, `98.8 m`) has `0` dip/azimuth fields among all `134` BSS WFS properties (explicitly caveated in `App.tsx:830`). *Proof*: `m1_pipeline_docs.json`, `m4_wave2_additions.json`.
- **[L10] Stale documentation & derived metadata gaps** (`Category`: Documentation & Metadata Hygiene (`docs/`, `ask/`, `data/`); `docs/spike-browser-llm.md:115`; `README.md:112`; `data/derived/prospectivity.json`; `web/public/data/favourability.json`): `docs/spike-browser-llm.md:115` states `19 of 112` BM25 overlap (actual `23/112`), `ask/.cache/compare.json` predates `MAP_WORDS`, and `prospectivity.json`/`favourability.json` omit `licence`/`source` metadata fields. *Proof*: `m1_pipeline_docs.json`, `m4_wave2_ask.json`.

---

## 5. Prospectivity Critique, Recomputation & Enhancement Ablations

### 5.1 Independent Recomputation & Metric Reconciliation (`007+030` & 5 Departments)

Independent recomputation from `data/raw/` (`docs/review/recompute_prospectivity.py`, `artifacts/m2_recompute.json`) achieves **`0.0` element-by-element discrepancy** against `data/derived/evidence.npz`, `data/derived/prospectivity.json`, `web/public/data/favourability.json` (thresholds, 1,001 `score_quantiles`, `district` [102] and `ardeche` [271] formation stats, `bounds`), `favourability.png`, and `evidence.png`:

- **Grid & Coverage (`007+030`, 100 m Lambert-93)**: Shape `[2125, 1279]` (`2,717,875` cells), `1,143,603` on-map cells (`42.0771%`), `30,798` Trias cells (`2.6931%`), `345,588` zero-score cells (`30.219%`), max score `0.98999995` (since `host=1` and `contact=1` are mutually exclusive; closest Trias cell to `contact_mask` is 100 m away: `0.5 + 0.3*(1 - 100/3000) + 0.2 = 0.99`).
- **Pre-registered & Post-hoc AUCs (`007+030`)**:
  - **Set A** (`9` sites on Trias): `auc_model = 0.97383`, `auc_baseline = 0.93098`, `diff = +0.04285` (i.i.d. 90% CI `[0.00452, 0.11474]`).
  - **Set A without off-raster site** (`8` sites in Trias cells): `0.99305` vs `0.98653`, `diff = +0.00652` (i.i.d. 90% CI `[0.00303, 0.00970]`). The 1 off-raster site (`030` `stratiform` `Pb,Zn` on thin `t5-6` at `(745111.3, 6306649.1)`, `d_trias = 0.0 m`) rasterizes to `cover` (`auc_baseline = 0.4865`, `auc_model = 0.8200`), accounting for 85% of Set A's headline gain.
  - **Set B** (`14` sites `<= 250 m` of Trias): `0.97030` vs `0.77225`, `diff = +0.19805` (i.i.d. 90% CI `[0.09914, 0.29981]`).
  - **Within-Trias AUC** (`8` sites in Trias cells): `model = 0.74209` (i.i.d. 90% CI `[0.61260, 0.86015]`), `contact = 0.70472`, `faults = 0.63647` (`007` 6 sites: `0.70010`; `030` 2 sites: `0.86805`).
- **5-Department Site Counts (`007, 012, 030, 034, 048`)**:
  - Current pipeline (`stratiform`/`occurrence`, current `parse_substances`): `007` (`6 / 6 / 6 / 9`), `030` (`3 / 8 / 13 / 15`), `012+034+048` (`0 / 1 / 11 / 24`), total **`9 / 15 / 30 / 48`** (raw and 1 km-deduped identical) — matching `README.md:178-179` and `docs/prospectivity.md:19-23` exactly.
  - Fixing `parse_substances()` (`stratiform`/`occurrence`, 1 km dedup): **`58`** (`11` Trias, `19 <= 250 m`, `34` Mesozoic). Adding `Amas` (`42`) + `Minéralisation disséminée` (`10`): **`110` raw** -> **`100` globally 1 km-deduped** (`18` Trias, `39 <= 250 m`, `68` Mesozoic).

### 5.2 Geological Cross-Check Against `largentiere-sources.md`

| Model Assumption (`prospectivity.py`) | Primary-Source Evidence (`largentiere-sources.md`) | Audit Verdict & Quantitative Finding |
|---|---|---|
| **Trias-only host (`H=1`, weight `0.5`)** | BRGM (1977): Trias is the largest single carrier (`p. 53`), with 3 bundles at Largentière (Middle–Upper Muschelkalk, `pp. 54–55`); *but* La Croix-de-Pallières & Saint-Félix-de-Pallières are hosted in **Hettangian dolomite** (`pp. 60–61`), and Les Malines in **Georgian (Cambrian) + Trias + Upper Bathonian dolomites** (`pp. 68–69`). | **Valid for Largentière-only**, **incomplete for Cévennes border**: on 5-dept curated Pb–Zn (`n=100`), Trias-only AUC drops to `0.78558` (`host_only=0.56908`); adding Hettangian/Bathonian/Cambrian dolomites (`7.29%` area) raises AUC to **`0.81087`** (`host_only=0.66022`, `m2_ablations.json`). |
| **Basement–cover contact (`<= 3 km`, weight `0.3`)** | BRGM (1977 `pp. 2, 53–56, 69`) & Aquilina et al. (2011 `p. 959` abstract): mineralization concentrates along the basement/cover interface & horsts, *but* extends 100 m *below* into Cambrian karst and basinward (*aval*). No source specifies `3 km`. | **Qualitatively supported, `3 km` heuristic**: `contact` alone achieves `0.70472` within Trias (peaking at `2000 m`: `0.74891`). Splitting basement shows **crystalline** contact (`0.73879`) beats **Permo-Carboniferous** contact (`0.59337`), though Aquilina (2011) links Permo-Carboniferous to S supply. |
| **Faults (`<= 1 km`, all directions equal, weight `0.2`)** | BRGM (1977 `pp. 54–55, 68–69`): **directly contradicted**—NW–SE faults controlled Triassic channels/ore healed by end-Trias, NE–SW faults are mostly post-Bathonian, **structural intersections** localize upper-bundle ore, and Les Malines breccias are N60–N80E. No source specifies `1 km`. | **Contradicted by genesis, constrained by 1:50k map**: `1:50k` `seg_nw_se_112_157` (`21,174` seeds) collapses within-Trias fault AUC to **`0.50978`** (random!), confirming `docs/prospectivity.md`. `observed_only` faults improve within-Trias AUC to **`0.75527`** (`faults=0.65914`), while `inferred_only` is pure noise (`0.33307`). Cross-azimuth intersections (`11,359` pts) score `0.55582` alone. |

### 5.3 Locally Benchmarked Enhancements vs Externally Gated Items

All ablation experiments below were run deterministically via `docs/review/ablate_prospectivity.py` (`artifacts/m2_ablations.json`, with the LODO background filter fixed and asserted):

#### A. Locally Benchmarked Enhancements (`L1–L5`)

| ID | Enhancement | Key Quantitative Benchmark (`artifacts/m2_ablations.json`) | Recommendation |
|---|---|---|---|
| **L1** | **5 km spatial-cluster bootstrap & LOCO CV** | `within_trias_auc` (`n=8`) collapses to `4` clusters (`[1,4,1,2]`, `p<=0.5 = 0.0036`); Set B (`n=14`) 90% diff CI widens `[0.0991, 0.2998] -> [0.0697, 0.3619]`. | **Adopt immediately** in evaluation reporting instead of i.i.d. bootstrap. |
| **L2** | **Target curation + mapped dolomite hosts** | On `5-dept` curated Pb–Zn (`n=100`): `trias_only` (`2.18%` area) scores `0.78558` (`host_only=0.56908`); `trias_hett_bath_camb_dol_weighted` (`7.29%`) scores **`0.81087`** (`host_only=0.66022`, `diff=+0.15065`, CI90 `[0.1177, 0.1839]`). On `007+030` (`n=58`): `0.87755 -> 0.89848` (`0.90167` binary). | **Adopt** for regional Cévennes-border scope (keep Trias-only option for Largentière-style). |
| **L3** | **Trias-priority `all_touched=True` or `50 m` grid** | `100m_all_touched_True_trias_priority` expands Trias `2.693% -> 3.410%`, captures `11` sites (`eliminates` off-raster Gard `t5-6` artifact), and drops Set A diff `+0.04285 -> +0.00440` (clarifying true gain). | **Adopt** if eliminating single-pixel sliver artifacts is desired; keep `all_touched=False` only with explicit off-raster disclosure. |
| **L4** | **Observed-only faults & crystalline contact** | `observed_only` faults improve `within_trias_faults` `0.63647 -> 0.65914` (`within_model 0.75527`); `inferred_only` scores `0.33307`; `crystalline_only` contact improves `within_contact` `0.70472 -> 0.73879` (`within_model 0.75333`). | **Adopt** `observed_only` fault filtering (low-complexity, reduces post-mapping noise); keep NW–SE-only disabled at 1:50k. |
| **L5** | **Simple regularized linear baselines under Spatial CV** | See Table below: `F=7` models overfit badly on `n=14..58` (`LODO CV` drops `-0.074` to `-0.207` below apparent AUC), whereas `F=4` expanded-host Logistic Regression on `5-dept` (`n=100`) generalizes stably (**`0.80899` LODO**, **`0.80808` LOCO**). | **Do not train multi-feature ML on `N <= 14`**; use `F=3..4` regularized linear models strictly as regional benchmarks on `n=100`. |

**Trained Baseline Spatial CV Comparison (Fixed LODO Background Filter, `artifacts/m2_ablations.json`)**:

| Dataset (`n`, 5 km clusters) | Model | Apparent AUC | LODO CV Mean | LOCO 5 km Mean | Interpretation |
|---|---|---:|---:|---:|---|
| `SetB_007_030_F3` (`14`, `8`) | `hand_set` (`0.5/0.3/0.2`) | `0.97030` | **`0.97030`** | **`0.97030`** | Fixed expert weights beat all trained baselines out-of-dept |
| `SetB_007_030_F3` (`14`, `8`) | `logreg_C1` / `ridge_a10` | `0.97363` / `0.97251` | `0.93104` / `0.95984` | `0.94332` / `0.96789` | Overfits even with 3 features at `n=14` |
| `SetB_007_030_F7_lit` (`14`, `8`) | `logreg_C1` / `ridge_a10` | `0.98716` / `0.98518` | `0.91316` / `0.89592` | `0.95130` / `0.97169` | Severe LODO generalization drop (`-0.074` / `-0.089`) |
| `Curated_007_030_F7_lit` (`58`, `15`) | `logreg_C1` / `ridge_a10` | `0.92303` / `0.92099` | `0.71562` / `0.80763` | `0.90735` / `0.90712` | `-0.207` LODO collapse (`030` drops to `0.67573`) |
| `Curated_5dept_F3` (`100`, `27`) | `hand_set` / `logreg_C1` | `0.78558` / `0.78618` | `0.78558` / `0.78348` | `0.78558` / `0.78162` | Hand-set `F=3` matches trained `F=3` across 5 depts |
| `Curated_5dept_F4_with_dol` (`100`, `27`) | `logreg_C0_1` / `logreg_C1` | `0.81480` / `0.81480` | **`0.80899`** / `0.80839` | **`0.80808`** / `0.80799` | Expanded dolomite feature beats Trias-only `0.78558` stably (`012`: `0.56495->0.64746`, `034`: `0.77513->0.82174`) |

#### B. Externally Gated or Sample-Size-Bounded Enhancements (`E1–E4`)

- **E1 — Subsurface 3D basal-Trias depth & Permo-Carboniferous wedge**: Blocked by absence of downhole lithologic logs in BSS WFS (even though `130/347` holes have `has_log = True`) and lack of a regional top-basement/top-Permian depth grid. Surface polygons cannot resolve downslope (*aval*) ore or `100 m` sub-unconformity Cambrian karst.
- **E2 — Triassic lithofacies & sulfate zonation**: Blocked because BD Charm-50 `S_FGEOL` lumps Largentière Triassic beds into coarse `t3-6a`/`t6b` polygons without subdividing siliceous basal arkoses (*couche 5*), barite vs gypsum/anhydrite sulfate zones, or the 2–10 m Middle Trias carbonate bar.
- **E3 — Mine-scale synsedimentary NW–SE faults**: Blocked by print-only *Mémoire du BRGM* n° 112 (Fogliérini et al. 1980) and paywalled Aquilina et al. (2011) full text; 1:50k `L_STRUCT` lacks most synsedimentary NW–SE channels and reflects mine-mapping density bias.
- **E4 — Non-linear / deep ML & hyperparameter search**: Fundamentally sample-size bounded (`N = 8–14` Trias-proximal sites in `4–8` spatial clusters; `n = 100` curated 5-dept sites in `27` clusters without tonnage/grade or unbiased negative labels).

---

## Appendix A — Lower-Confidence, Theoretical, and Non-Reproduced Observations

*(Strictly excluded from Section 4 main findings and severity counts.)*

1. **Unexecuted Browser WebGPU & Chrome Prompt API Runtimes (`web/src/ask/{model.worker.ts,chromeModel.ts}`)**: Audited statically and via Vite SSR unit tests (`vitest`), not executed inside live headless Chromium with WebGPU or Chrome 148+ Gemini Nano weights.
2. **Verified-Benign / Non-Reproduced Pipeline & Ask Hypotheses**:
   - **`007`/`030` border overlap painter's order (`prospectivity.py`)**: `007` and `030` `S_FGEOL` overlap by `0.0134 km²` (`0.005 km²` rock-class mismatch), but reversing rasterization order (`030` then `007`) causes **`0` cell differences** at 100 m (`artifacts/m4_wave2_additions.json`).
   - **Polygon validity after `simplify(10.0)` and 5-decimal GeoJSON rounding**: `0` invalid polygons across all 5 departments before/after simplification, reprojection, and in `geology.geojson`; `gpd.clip(geology.geojson, DISTRICT)` succeeds cleanly (`1,624` features, no `TopologyException`, `artifacts/m4_wave2_additions.json`).
   - **`cmyk_to_hex(-1, 0, 0, 0)` & `faults_2154` pre-filter empty geometries**: `0` negative CMYK rows in all 5 `S_FGEOL` files, `0` null colors in `legend.json`, and `0` empty/null geometries in `007` `L_STRUCT` before `to_web` (`artifacts/m1_pipeline_docs.json`, `artifacts/m4_wave2_additions.json`).
   - **Regex false-positive hypotheses (`PURPOSE_WORDS` `\beau`, `PURPOSES` `"OR."`/`"FER"`)**: `0` false matches on `"beaucoup"`/`"plateau"` and `0` `"OR."`/`"FER"` substring false positives across all `674` raw BSS records (`artifacts/m4_wave2_additions.json`, `artifacts/m4_wave2_ask.json`).
   - **`locate.ts:56-59` `distanceM` missing `Math.min(1, a)` clamp**: Theoretical `NaN` for near-antipodal rounding (`0` NaNs observed in antipodal sweep).
3. **Minor Methodological Caveats in `docs/review/ablate_prospectivity.py`**:
   - `LOCO 5km` passes `train_bg_mask=None`, retaining background cells inside the held-out 5 km cluster while holding out that cluster's positive sites; both LODO and LOCO score held-out positives against the global `on_map` array so `hand_set` stays invariant across folds.
   - `vector_exact_boundary` captures `2` `Polygon` intersections (`area = 0.0 m²`, degenerate) alongside linear intersections (`docs/review/.agents/challenger_wave2_1/challenge_probes.json` / `docs/review/.agents/challenger_wave2_1/analysis.md`; promoted pipeline additions are stored in `artifacts/m4_wave2_additions.json`).
   - `build_curated_sites()` 1 km deduplication is file-order dependent across `10` multi-site 1 km cells in `curated5` (e.g. shifting `030` vs `034` count by `1` on border cell `(755, 6317)`).
4. **Inaccessible Primary Literature (`largentiere-sources.md`)**: Fogliérini, Samama & Rey (1980, *Mémoire du BRGM* n° 112, print-only) and Aquilina, Boulvais & Mossmann (2011, full text paywalled; abstract `p. 959` only) remain inaccessible and cannot be used to test deeper genetic or lithogeochemical hypotheses locally.
