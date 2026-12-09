# Favourability for Largentière-type Pb-Zn: an expert-weighted model and its test

This is a favourability ranking, not a resource estimate or a drilling
recommendation. It ranks 100 m cells of the Ardèche and Gard geological maps by
how closely they match a simple deposit model, then checks that ranking against
the known deposits.

![Favourability score over Ardèche and Gard, with the test sites circled](prospectivity-score.webp)

*Score from 0 (blue) to 1 (yellow). Circles show the Pb-Zn test sites: cyan on
the Trias, blue within 250 m of it, grey further away.*

## Why not a trained model

A trained model needs enough examples to fit and to test. Counting
Largentière-type Pb-Zn sites (stratiform deposits and occurrences, not veins) in
the BRGM 1:50 000 maps, one site per 1 km cell:

| Host rock | Ardèche | Gard | Lozère, Hérault, Aveyron | Total |
|---|---|---|---|---|
| Triassic formations | 6 | 3 | 0 | **9** |
| Within 250 m of the Trias | 6 | 8 | 1 | 15 |
| Any Mesozoic cover (Trias, Lias, Jurassic) | 6 | 13 | 11 | 30, of several deposit types |

Nine is too few, and pooling the looser sets would mix in other deposit types
(for example Bathonian dolomite-hosted deposits like Les Malines). So the
weights were set by hand from the deposit model and written down before any
score was computed. Nothing is fitted to the deposits, so every one of them is
test data.

## The model

Three layers on a 100 m grid (Lambert-93). Rock classes come from the legend
descriptions, because the notations are ambiguous.

| Layer | Value per cell | Weight | Geological reason |
|---|---|---|---|
| Host rock | 1 on Triassic units, else 0 | 0.5 | Largentière's ore lies in Triassic beds (Middle–Upper Muschelkalk, BRGM 1977) |
| Basement–cover contact | 1 − distance / 3 km, floored at 0 | 0.3 | the ore sits at the base of the Trias, just above the crystalline basement |
| Faults | 1 − distance / 1 km, floored at 0, all directions | 0.2 | fluids are thought to have risen along faults at the edge of the Cévennes basement high |

Fault direction is not weighted. That was decided before the BRGM report was
read; the report points to NW-SE faults instead (see Sources), but the map
barely shows them. The fault weight is kept low, for two reasons.
Some mapped faults are younger than the ore, and faults tend to be mapped in
more detail around mines.

Sources. The weights were set from the first two, before the BRGM report was
read; the report was checked afterwards:

- Henry et al. 2001, *Geophysical Journal International* 145:368,
  doi:10.1046/j.0956-540x.2001.01382.x (abstract): Cévennes-border deposits,
  including Largentière, are of Mississippi Valley type (lead-zinc deposited by
  basin fluids in sedimentary rocks).
- Aquilina, Boulvais & Mossmann 2011, *Mineralium Deposita* 46:959–979, "Fluid
  migration at the basement/sediment interface along the margin of the Southeast
  basin (France): implications for Pb–Zn ore formation" (abstract only).
- BRGM 1977, report RR-41430-FR, volume 2, "Les gisements de Pb-Zn français"
  (read after the first run; PDF pages): the Largentière host is Middle–Upper
  Muschelkalk (p. 144), in three ore bundles. NW-SE faults (Run, Madeleine)
  strongly control the Triassic deposits and ore (pp. 144–145), while the
  NE-SW faults (Chassiers, Malet) are mostly post-Bathonian (p. 144). Rich ore
  sits where structures intersect (p. 144). This contradicts the model's
  equal weighting of fault directions. But the 1:50 000 map barely shows the
  NW-SE set around the mines: within 5 km of the four Largentière sites it has
  0.3 km of NW-SE faults against 63 km NE-SW, and the nearest mapped NW-SE
  fault is 4.7–6 km from them (2.1–4 km if direction is taken per segment
  rather than from a fault's two ends). Around all six Ardèche sites it is
  38 km against 120 km, most of the NW-SE length near the site by Aubenas.
  (An earlier version said "6 km against 59 km": the 6 km was the mean per
  site, not the length within 5 km of the sites.) A NW-SE weighting would
  rest on an almost empty layer, so the model was not revised. Read the fault layer as distance to the large,
  mostly younger NE-SW faults, not to the ore-controlling faults BRGM describes.
- Not read: Fogliérini, Samama & Rey 1980, *Mémoire du BRGM* 112 (print only).
- No source gives the 3 km and 1 km reaches: they are assumptions.

## The test, fixed before the first run

The measure is the success-rate AUC: for each site, the share of the map ranked
below its cell, with ties counted half. It is 0.5 for a random map, higher is
better. The baseline is the host layer alone ("be on the Trias"). The model
counts as better only if the 90% bootstrap interval of the AUC difference lies
above zero.

| Test set | Sites | Model AUC | Baseline AUC | Difference (90% interval) | Better? |
|---|---|---|---|---|---|
| A: on the Trias | 9 | 0.974 | 0.931 | +0.043 (+0.005 to +0.115) | yes |
| B: within 250 m of the Trias | 14 | 0.970 | 0.772 | +0.198 (+0.099 to +0.300) | yes |

Both pass, but the headline numbers overstate the gain:

- **Set A:** most of the gain comes from one Gard site, a stratiform Pb-Zn
  deposit on a thin `t5-6` Triassic polygon (Lambert-93 745 111, 6 306 649).
  Its point is on the Trias, but its 100 m cell takes the class of a
  neighbouring unit, so the baseline gives it 0.49. Without it the gain falls
  from +0.043 to +0.007: that one site accounts for about 85% of Set A's gain.
  The within-Trias rank below is therefore computed on the other 8.
- **Set B:** the comparison favours the model by construction. These sites are
  off the Trias by definition, so the baseline cannot score them, while any
  proximity layer can.

## Checks added after the first run

The tests below were not fixed in advance, and are reported as such:

| Check | Result |
|---|---|
| Set A without the site off the Trias raster (8 sites) | +0.0065 (+0.003 to +0.010): still above zero, but small |
| Rank among Triassic cells only (0.5 = random) | **0.74** (0.61 to 0.86) |
| … contact layer alone / faults layer alone | 0.70 / 0.64 |
| … Ardèche sites (6) / Gard sites (2) | 0.70 / 0.87 |

Added after the code audit of December 2026: the deposits are clustered, so the
intervals above (sites resampled one by one) are too narrow in principle. The
same tests, resampling whole groups of deposits that lie within 5 km of each
other (single linkage), and the range of the result when each group is left
out in turn:

| Check | Groups (sizes) | 90% interval, groups resampled | Leaving one group out |
|---|---|---|---|
| Set A difference | 5 (1, 4, 1, 1, 2) | +0.005 to +0.136 | +0.007 to +0.073 |
| Set B difference | 8 | +0.070 to +0.362 | +0.150 to +0.275 |
| Set A without the off-raster site | 4 (1, 4, 1, 2) | +0.004 to +0.010 | +0.005 to +0.008 |
| Rank among Triassic cells | 4 (1, 4, 1, 2) | 0.64 to 0.88 (≤ 0.5 in 0.4% of resamples) | 0.70 to 0.79 |

All stay above zero (or above 0.5), and leaving out the four-site Largentière
group does not remove the signal. With 4 to 8 groups, though, these intervals
are rough themselves: read them as "positive, size uncertain".

The same audit split two layers, outside the pipeline and also post hoc (007
and 030, within the Trias, 0.5 = random): observed faults alone rank the
deposits at 0.66 and inferred faults at 0.33, below random, so the dashed
faults add noise; the contact with crystalline basement alone ranks them at
0.74 and the contact with Permo-Carboniferous basement at 0.59. The model
keeps all faults and all basement, as fixed in advance.

**Reading:** on the whole map, "be on the Trias" does almost all the work. The
Trias covers 2.7% of the map, and the deposits sit on it. Within the Trias, the
contact and fault layers move the deposits into roughly the top quarter of
Triassic cells instead of the middle. That is a real but modest signal from 8
sites. Six of them are a few kilometres apart around Largentière, so they are
closer to 4 independent tests than 8 (see the grouped intervals above). The two Gard sites, outside the district, also score
above random, which is encouraging but weak.

## Limits

- 8 to 14 test sites, spatially clustered. The pre-registered bootstrap
  treats them as independent, which they are not; the grouped check above
  corrects for that, but with only 4 to 8 groups.
- Mapped faults are biased toward mined areas, which flatters the fault layer.
- Deposits are recorded as surface points. Ore at depth under younger cover is
  not represented.
- No geochemistry or geophysics yet. A geologist should review the layers
  before this is shown as more than a method demonstration.

## Reproduce

```bash
cd pipeline
uv run prospectivity   # writes data/derived/evidence.npz and prospectivity.json
```

It also writes the app's layer to `web/public/data/`:
- `favourability.png`: the top 10% of the map in three classes, reprojected to Web Mercator and cut to Ardèche.
  It is drawn from `evidence.png` pixel by pixel, with the same 8-bit layers and the same arithmetic as the
  app, so a cell's colour always matches the class the "why this cell" panel gives it.
- `evidence.png`: the three layers packed in its colour channels, read by the "why this cell" panel.
- `favourability.json`: bounds, weights, class thresholds, score quantiles and the test summary, with its source and licence.

The question service (`ask/`) reads `favourability.json` and `evidence.png` too, so
it can explain a formation's or a selected cell's rank with the same numbers.
The per-formation shares in the JSON cover the Largentière district and all of
Ardèche.

A wider top 10–25% class was dropped from the display: it shaded nearly every
cell within 100 m of a fault, which is the weakest layer.
