// "Ask the map" with the model in this browser: the engine's data, built once from the app's
// files, and the formation under a selected favourability cell.
import type { Feature, MultiPolygon, Polygon } from 'geojson';
import { DATA_URL, type Borehole, type LegendEntry, type SiteFeature } from '../data';
import { FAVOURABILITY_URL, type Cell } from '../favourability';
import type { BrowserModel } from './browserModel';
import { ASK_INDEX_URL, buildAskData, type AskIndex } from './data';
import { ask, type AskData, type AskResult, type FavMeta } from './engine';
import { legendSearch } from './legendSearch';
import { MODEL_LABEL } from './opfs';

const MAX_NEW = { plan: 300, answer: 300 };

let index: Promise<AskIndex> | null = null;
let favMeta: Promise<FavMeta | null> | null = null;

async function askData(legend: Map<number, LegendEntry>, boreholes: Borehole[], sites: SiteFeature[]): Promise<AskData> {
  index ??= fetch(ASK_INDEX_URL).then((r) => {
    if (!r.ok) throw new Error('ask_index.json is missing: rebuild the data with the pipeline (build-layers).');
    return r.json() as Promise<AskIndex>;
  });
  favMeta ??= fetch(FAVOURABILITY_URL.meta).then((r) => (r.ok ? (r.json() as Promise<FavMeta>) : null), () => null);
  const rows = [...legend.values()];
  return buildAskData(rows, boreholes, sites, await index, await favMeta, legendSearch(legend));
}

// ---- formation at a point: the geology polygons, loaded only for a cell question ----

type Ring = number[][];
type Shape = { code: number; bbox: [number, number, number, number]; polygons: Ring[][] };
let shapes: Promise<Shape[]> | null = null;

function inRing(ring: Ring, x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

async function formationAt(lon: number, lat: number): Promise<number | null> {
  shapes ??= fetch(DATA_URL.geology)
    .then((r) => r.json() as Promise<{ features: Feature<Polygon | MultiPolygon, { legend_code: number }>[] }>)
    .then((fc) =>
      fc.features.map((f) => {
        const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
        const xs = polygons.flatMap((p) => p[0].map((c) => c[0]));
        const ys = polygons.flatMap((p) => p[0].map((c) => c[1]));
        return { code: f.properties.legend_code, bbox: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], polygons };
      }),
    );
  for (const s of await shapes) {
    const [x0, y0, x1, y1] = s.bbox;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    // Inside the outer ring and outside every hole.
    if (s.polygons.some((p) => inRing(p[0], lon, lat) && !p.slice(1).some((h) => inRing(h, lon, lat)))) return s.code;
  }
  return null;
}

export type SelectedCell = { lon: number; lat: number; cell: Cell };

export async function askInBrowser(
  model: BrowserModel, question: string, legend: Map<number, LegendEntry>, boreholes: Borehole[], sites: SiteFeature[],
  selected: SelectedCell | null, onAnswerText: (text: string) => void,
): Promise<AskResult> {
  const data = await askData(legend, boreholes, sites);
  const picked = selected && { ...selected.cell, lon: selected.lon, lat: selected.lat, formation: await formationAt(selected.lon, selected.lat) };
  let streamed = '';
  return ask(
    data,
    (system, user, step) =>
      model.chat(system, user, MAX_NEW[step], step === 'answer' ? (t) => onAnswerText((streamed += t)) : undefined),
    MODEL_LABEL,
    question,
    picked,
  );
}
