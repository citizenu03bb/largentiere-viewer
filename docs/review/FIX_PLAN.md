# Fix & refactor plan: audit of `f5c71d4`

Source: `docs/review/AUDIT_REPORT.md` (26 findings: 5 High, 11 Medium, 10 Low).
State on 2026-12-09: PR #1 (`feature/locate-me`) is merged into `origin/main` (`82e29be`); no local work is ahead of it.
High-severity findings were spot-checked in the code and are confirmed (H1 regexes, H2 bbox test at `App.tsx:375`,
H3 fixed 430 px padding at `App.tsx:480`, H4 `server.py` only catches `httpx.HTTPError`, M1 `App.tsx:421`).

## Status (updated 2026-12-09, after Wave 5)

| Wave | State |
|---|---|
| 0 Housekeeping | **Done** (2026-12-09): `AUDIT_REPORT.md`, `FIX_PLAN.md` and the probe scripts committed with repo-relative paths; `docs/review/artifacts/` (regenerate with `bash docs/review/run_all.sh`) and `.agents/` (the audit's agent notes) gitignored; merged local branches and the Wave 2 worktree removed. |
| 1 Ask engine | **Done**: PR #2 (`fix/audit-ask-and-viewer`), commit `ad68e0c`; PR #2 merged into `main` as `1aa8a91` on 2026-12-09. |
| 2 Viewer | **Done**: same PR #2, commit `745fec9` (made in a separate worktree session, merged as `03462c5`). |
| 3 Pipeline data | **Done**: PR #3 (`fix/audit-pipeline-data`, commit `ec2fe2d`), merged into `main` as `08808e2` on 2026-12-09. See the Wave 3 outcome below. |
| 4 Prospectivity & docs | **Done** without H5: PR #4 (`fix/audit-prospectivity-docs`, commit `58ed8d7`), merged into `main` as `8e130a2` on 2026-12-09. See the Wave 4 outcome below. |
| 5 CI & licences | **Done**: PR #5 (`fix/audit-ci-licences`, commit `b33f8d5`), merged into `main` as `72d0c6d` on 2026-12-09. Its `pull_request` run of the new job passed; the first `main` run (with deploy) was still running when recorded. See the Wave 5 outcome below. |

Decisions:
- **H5 deferred** (2026-12-09): leave the target extraction, the site kinds and the Trias-only host scope as they are for now,
  including the `parse_substances` fix. Revisit after Waves 3 to 5.
- **Licence: MIT** for the code and docs (see Wave 5 for the reasoning and the data notices).
- **Codex is not used**: its weekly quota is reserved for another project. Mechanical waves go to Sonnet subagents.
- One PR for several waves is fine when they are verified together (PR #2 holds Waves 1 and 2).

Found while testing Wave 1, fixed on `fix/depth-or-range`: "deeper than X **or** shallower than Y" was applied as *and*,
so it matched no borehole at all (0 of 342 instead of 68). A minimum above the maximum now keeps the depths
outside that band, in both engines; no plan schema change was needed.

## Ground rules

- One branch per wave, cut from an up-to-date `main`; one PR per wave.
- Every fix lands with a regression test taken from the audit probe that found it
  (`docs/review/*.py|mjs` are the source of the inputs; the tests go in `ask/tests`, `pipeline/tests`, `web/src/**/*.test.ts`).
- `engine.py` is the source of truth for the Ask rules: `web/src/ask/spec.json` is generated from it
  (`spec.py`, guarded by `test_web_spec_is_current`). Regex fixes are made once in Python and regenerated;
  only non-regex logic has to be mirrored by hand in `engine.ts`.
- `web/public/data/` is not tracked; CI rebuilds it. Pipeline fixes ship as code, and the data changes on the next deploy.
- Science changes (Wave 4) keep the pre-registered results intact and add new results beside them, disclosed as post hoc.

## Wave 0: housekeeping (inline, ~5 min)

1. `git switch main && git pull --ff-only`; delete the merged local `feature/locate-me` (optional).
2. Decide what to do with `docs/review/`: recommended = commit `AUDIT_REPORT.md` + `FIX_PLAN.md`, keep the scripts
   (replace their absolute home-directory paths with repo-relative ones), and gitignore `artifacts/` and `.agents/`.

## Wave 1: Ask engine correctness (`ask/` + `web/src/ask/engine.ts`): DONE in PR #2

| Finding | Fix |
|---|---|
| H1 | Build `SUBSTANCE_WORDS` from the union of `SUBSTANCE_NAMES` + the generic words (ore, metal, …) so the two can never drift. `lead` → `\blead\b` (and `leads`), add `antimoine`/`antimony`, `galène`. Tests: galena / galène / sphalerite / blende / baryte / arsénopyrite / antimoine keep their filter; "leading cause" is off-map. |
| H4.1 | Clamp `lat` to ±85.0511 (Web Mercator) in `Point`, or guard `favourability.py:33`. |
| H4.2 | `server.py`: model-format errors (`KeyError`, `ValueError`, `json`) → 502; bad embeddings → 502; zero-norm query vector → skip retrieval instead of NaN ranking. |
| H4.3 | Depth parser: a strict number pattern (thousands separators `1,500`/`1 500`, one decimal mark), so `500.5.5 m` is not a depth and `1,500 m` is 1500. |
| M9.1 | `_clean_filter` rejects `bool`; `Plan.parse` drops a bad field instead of the whole plan; reject `NaN`/`Infinity`; non-greedy / first-balanced JSON extraction. |
| M9.2–M9.4 | `area` rule symmetric; no favourability notes on a refusal; skip the legend search when there is no `legend_query`. |
| M9.5 | When the selected cell's formation is not in the top 4, add its legend line to the prompt. |
| M9.6, L5 | `validate_citations` handles `[F-99 (grès)]`, bare `F-99`, and cleans `",."` left after stripping. |
| L4 | `topShare(1.0)` clamp to ≥ 0 (both languages); `App.tsx:850` uses `pyFixed`. |

Exit: `ask` pytest + `web` vitest (parity fixtures regenerated) green; the live Ollama probe for galena/blende rerun once.

## Wave 2: web viewer, DONE in PR #2 (`web/src/App.tsx`, `locate.ts`, `browserAsk.ts`, `Ask.tsx`, `chromeModel.ts`)

| Finding | Fix |
|---|---|
| H3 | `fitBox` padding depends on the layout: side panel only when wide enough; on narrow screens, padding against the panel's real height at the bottom; never let padding exceed the viewport. Wrap in try/catch as a last resort. |
| H2 | "Inside Ardèche" = a formation under the fix, not the bbox. `awayM` = distance to the nearest geology polygon (or to the department outline). No fly-to until `meta` and the geology index are loaded; `.catch()` on the metadata fetch; show `nearby` when `code === null`. |
| M8 | Replace 24-point ring sampling with exact point-to-ring distance (bbox prefilter) within `reach`. |
| M1 | `onGround` also accepts `info.layer.id === 'terrain'`. |
| M9.7 | Chip clicks inside a cell explanation don't clear the cell selection (keep the cell ring; the chip highlights separately). |
| L6, L8 | **Refactor**: one `geometry.ts` (`inRing` with the same boundary semantics as Shapely `.contains`, `formationAt`, distances) used by both `locate.ts` and `browserAsk.ts`; tests on real formations, not just squares. `"about 0.0 km"` → metres under 1 km. |
| L7 | Dispose the sibling Chrome session on a failed `load`; `maxLength` on the textarea; fallback label for unknown borehole chips; reuse the loaded geology instead of fetching it again in `browserAsk.ts`; favourability flag in browser mode from the cell, not hardcoded. |
| Refactor | `App.tsx` is 892 lines: move `LocationPanel`, `SelectionPanel` and the viewport helpers (`fitBox`, `flyTo`) into their own files **while** fixing them, with no big-bang rewrite. |

Exit: vitest + `tsc -b` + build green; checked in the preview at 375 px and 1280 px, in 2D and 3D.

## Wave 3: pipeline data hygiene (`pipeline/`)

| Finding | Fix |
|---|---|
| M2 | Shapely 2.2 is locked: use `shapely.coverage_simplify` (shared edges stay shared) instead of per-polygon `simplify`; `ask_index`/`boreholes` host lookup on the **unsimplified** geometry. Test: 0 overlaps, site 13 hosted. |
| M3 | Treat `-999` (and similar sentinels) as missing, then fall back to `z_bdalti`. |
| M4 | Legend key = `(CODE_LEG, NOTATION)`, or a new stable id when a department reuses a code; fail loudly on collision. |
| L1 | Drop line features that collapse to a point after rounding. |
| L2 | Keep every formation in `district_area_km2` (show "< 0.01 km²" instead of "not mapped"). |
| L9 | Document the shared 6-decimal coordinates; no data change. |

Exit: pipeline pytest green; `build-layers` + `prospectivity` rerun locally; Wave 1/2 parity fixtures regenerated if they move.

Outcome (2026-12-09):
- M2: geology goes through `shapely.coverage_simplify` (0 overlaps on 007, was 13,523). Its tolerance is
  Visvalingam-Whyatt, not a distance: **15 m** matches the old 10 m Douglas-Peucker deviation (p95 ~12 m) but the file grows
  8.66 → 12.5 MB (gzip 1.8 → 2.7 MB); 10 m would be 15.5 MB. One constant (`SIMPLIFY_M["geology"]`) if that trade-off should change.
  `ask_index.json` is computed on the unsimplified polygons (`build_ask_index(data_dir, geology)`), and the Python engine
  now reads hosts, district areas and bounds from that file (`MapData._use_index`), so both engines agree. Moved hosts are
  exactly the audit's: site 13 → 16 (Fz), 14 → 285, 88 → 231; BSS001ZVTY → 16, BSS002AQSR → 318, BSS002AREN/ARFS → 209, BSS002ARNL → 207.
- M3: `-999`/`-9999`/`-99999` are missing values. The 5 holes have no `z_bdalti` either, so the existing "known collar" rule
  now **leaves them out**: 347 → 342 boreholes (geothermal 5 → 2). Keeping them would need a collar from the terrain in the web app.
- M4: `unique_legend_codes`: a reused `CODE_LEG` keeps its code for the first notation (sorted), the k-th gets `code*1000+k`
  (012: 282 `ñBtû`/`o1-2`; 034: 85, 111, 112); `ValueError` if a code still means two things. 007 is unchanged.
- L1: 25 collapsed fault segments dropped (10,495 → 10,470 features). L2: `district_area_km2` keeps codes 23, 312, 317
  (0.0); both engines say "< 0.01 km² in the district". L9: documented in `boreholes.py`, no data change.
- `prospectivity` outputs are byte-identical (it reads the raw shapefiles). Parity fixtures regenerated.
- Merged PR #2 first, rebased Wave 3 on it, and regenerated `web/src/ask/fixtures.json` on the merged engine (amended into
  `ec2fe2d`). On the merged code: pipeline 75, ask 89, web 114 tests pass; `tsc -b` and the build pass.

## Wave 4: prospectivity & documentation

| Finding | Fix |
|---|---|
| M5 | Easy, do it anyway: write `sites_in_trias_cells = 8` beside the 9 and use it in `App.tsx:662`, `engine.py:323`, `engine.ts:247`; disclose the off-raster Gard `t5-6` site that drives most of Set A's gain. |
| M7 | Draw `favourability.png` from the same quantized scores that `evidence.png` holds (0 mismatches by construction). |
| M6 | Report 5 km cluster bootstrap / LOCO CIs beside the i.i.d. ones; correct the "6 km NW-SE vs 59 km" sentence; mention the observed-vs-inferred fault and crystalline-vs-Permo-Carboniferous ablations. |
| H5 | **Deferred** (decision of 2026-12-09: leave as is for now). Options kept for later: (a) fix `parse_substances` (French names, parentheses, semicolons, drop `Q` as a substance) and add `Amas` / `Minéralisation disséminée` to the site kinds, which is plain data correctness; (b) separately, a "regional Cévennes border" variant with Hettangian + Bathonian + Cambrian dolomite hosts (AUC 0.786 → 0.811 on 100 curated sites), kept apart from the pre-registered Largentière model. |
| L3, L10 | README "13 legend texts mention mineralisation" → "13 mention filon"; `19/112` → `23/112`; add `source`/`licence` to the derived JSON. |

Outcome (2026-12-09), all post hoc and disclosed as such; the pre-registered results are unchanged:
- M5: `favourability.json` `test.sites_in_trias_cells = 8` beside `sites_on_trias = 9`; `App.tsx` and both Ask engines
  now say "the 8 known deposits". `prospectivity.json` `post_hoc.off_raster_sites` names the Gard `t5-6` site, and
  `docs/prospectivity.md` says it carries ~85% of Set A's gain (+0.043 → +0.007 without it).
- M7: `favourability.png` is painted from the reprojected `evidence.png` with the app's own arithmetic
  (`evidence_score`, `class_image`): 0 mismatched pixels, was 241.
- M6: `post_hoc.clustered_5km` (single-linkage 5 km groups, group bootstrap + leave-one-group-out) for A, B,
  A-without-off-raster and within-Trias; matches the audit (B 90% CI +0.070 to +0.362, within-Trias 4 groups,
  p ≤ 0.5 = 0.0036). The app's panel shows the grouped within-Trias interval (0.64–0.88) beside the i.i.d. one.
  `docs/prospectivity.md`: the "6 km vs 59 km" sentence corrected (0.3 vs 63 km around the four Largentière sites;
  38 vs 120 km around all six), the grouped table, and the audit's observed/inferred-fault and
  crystalline/Permo-Carboniferous splits (reported, not adopted).
- L3, L10: README "13 mention veins (filon) and 2 mineralisation"; spike doc 23/112; `source` and `licence`
  in `prospectivity.json` and `favourability.json`.

## Wave 5: CI, supply chain, licences

| Finding | Fix |
|---|---|
| M11.1 | `uv run --frozen`; pin actions to commit SHAs; `sha256sum -c` on the BRGM zips (checksums committed); cache key from those checksums; `paths-ignore` for docs. |
| CI for PRs | PR #2 ran no checks: `pages.yml` only runs for `main`. Add a test job on `pull_request` (pytest for `ask` and `pipeline`, vitest, `tsc -b`, build) that never deploys. It needs the BRGM data, so reuse the cached download step, or let the data-dependent tests skip as `engine.test.ts` already does without `web/public/data`. |
| M11.2 | **Decided: MIT.** Add `LICENSE` (MIT; copyright holder = the author name on the commits) and `"license": "MIT"` in `pipeline/pyproject.toml`, `ask/pyproject.toml` and `web/package.json`. Add a "Data and models" section to `README.md`: BRGM BD Charm-50 and BSS, and IGN basemaps, under Licence Ouverte / Etalab 2.0 (the derived files in `web/public/data` inherit it and keep the attribution); Gemma 4 under the Gemma Terms of Use and Gemini Nano under Google's terms, both downloaded by the user's browser, not redistributed. In `App.tsx` complete the IGN credit with "Licence Ouverte Etalab 2.0", and in `Ask.tsx` link the model's terms where the model is offered. |
| M10 | Pin the Hugging Face model to a commit hash instead of `resolve/main/`, and verify a checksum before using the byte offsets; fall back to copy+delete when `FileSystemFileHandle.move` is missing; document the BM25-vs-embedding gap (or add the mineral synonyms to the BM25 index). |

Outcome (2026-12-09):
- CI: `pages.yml` is now "CI and Pages": it runs on `pull_request` too, rebuilds the data, runs pipeline and ask pytest,
  vitest, `tsc -b` and the build, and only `main` uploads and deploys (deploy has its own `pages: write`/`id-token`
  permissions; the workflow default is `contents: read`). Data-dependent tests run in full rather than skip.
- M11.1: `uv run --locked` (stricter than `--frozen`: fails if a lock is stale); actions pinned to commit SHAs with the
  release in a comment; `data/bdcharm50.sha256` checked with `sha256sum -c` (matched a fresh BRGM download on
  2026-12-09); cache key from that file; `paths-ignore` for `**.md` and `docs/**`. `actionlint` passes.
- M11.2: `LICENSE` (MIT, Patrick Kappeler, 2026); `license = "MIT"` in both pyprojects and `web/package.json`; README
  "Data and licences" names the code licence and adds the two models; IGN credit says Licence Ouverte Etalab 2.0; the
  model offer in `Ask.tsx` links each model's terms. **Correction to this plan:** Gemma 4 is under **Apache-2.0**
  (Hugging Face model card, `ai.google.dev/gemma/docs/gemma_4_license`), not the Gemma Terms of Use.
- M10: the model is pinned to commit `6f21c99` (`main` on 2026-10-13) for the tokenizer, config, decoder and the
  embedding file; both weight files are checked against their LFS size and SHA-256 while they download
  (`@noble/hashes`, streaming), and a cached file of the wrong size is downloaded again; files from the old `main`
  URLs are removed on load (existing users download the model once more). `move()` falls back to copy + delete.
  BM25 maps ore minerals to the mineralised veins and Muschelkalk to "Trias moyen" (documented in the spike doc).
- Not checked: the model download itself in a browser with enough storage (the checksum path runs only there).

What remains after Wave 5: H5 (deferred), the "or" between depth limits, and Wave 0 (`docs/review/` still untracked;
deleting the merged local branches).

## Execution and quota

Snapshot from `aiu` (2026-12-09): Claude 5-hour window 51%, weekly 61%, **1 full reset that expires in about 1 day 5 hours**;
Codex 5-hour window 0%, weekly 70%, with resets; Gemini 5-hour window 95%.

- Waves 1 and 2 ran in parallel (Wave 1 inline, Wave 2 in a worktree session on Sonnet) and merged cleanly.
- Waves 3 and 5 are mostly mechanical and well specified above: give them to Sonnet subagents.
  Codex is out: its weekly quota is reserved for nanobot.
- Wave 4 waits for the two decisions (H5 scope, licence).
- Spend the current Claude window first, then use the full reset when it runs out; it expires in about 29 hours,
  so it is worth using before then rather than saving it.

### Why MIT

- The project is a public portfolio piece: MIT is the shortest, best-known permissive licence, so readers and employers can
  reuse the code without legal review. Apache-2.0's patent grant matters little for a viewer with no patentable method.
- It doesn't clash with the data: BRGM and IGN data stay under Licence Ouverte / Etalab 2.0 (attribution required), which
  is stated separately, so the code licence doesn't have to cover them.
- The models are not in the repository, so their terms are a notice, not a licence question.

