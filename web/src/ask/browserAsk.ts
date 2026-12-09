// "Ask the map" with a model in this browser (Chrome's own, or Gemma 4 E2B): the engine's data,
// built once from the app's files, and the formation under a selected favourability cell.
import type { Feature, MultiPolygon, Polygon } from 'geojson';
import { DATA_URL, type Borehole, type LegendEntry, type SiteFeature } from '../data';
import { FAVOURABILITY_URL, type Cell } from '../favourability';
import type { BrowserModel } from './browserModel';
import { CHROME_LABEL, type ChromeModel } from './chromeModel';
import { ASK_INDEX_URL, buildAskData, type AskIndex } from './data';
import { ask, PLAN_SCHEMA, type AskData, type AskResult, type FavMeta } from './engine';
import { legendSearch } from './legendSearch';
import { MODEL_LABEL } from './opfs';

const MAX_NEW = { plan: 300, answer: 300 };

/** Load once and keep the result; a failed load is forgotten, so the next question tries again. */
function cached<T>(load: () => Promise<T>): () => Promise<T> {
  let p: Promise<T> | null = null;
  return () => {
    if (!p) {
      p = load();
      p.catch(() => (p = null));
    }
    return p;
  };
}

async function fetchJson<T>(url: string, missing: string): Promise<T> {
  const r = await fetch(url);
  if (!r.ok) throw new Error(`${missing} (HTTP ${r.status})`);
  return r.json() as Promise<T>;
}

const index = cached(() => fetchJson<AskIndex>(ASK_INDEX_URL, 'ask_index.json is missing: rebuild the data with the pipeline (build-layers)'));
// Optional: absent when the favourability layer was not built. A network error is retried next time.
const favMeta = cached(() => fetch(FAVOURABILITY_URL.meta).then((r) => (r.ok ? (r.json() as Promise<FavMeta>) : null)));

async function askData(legend: Map<number, LegendEntry>, boreholes: Borehole[], sites: SiteFeature[]): Promise<AskData> {
  const fav = await favMeta().catch(() => null);
  const rows = [...legend.values()];
  return buildAskData(rows, boreholes, sites, await index(), fav, legendSearch(legend));
}

// ---- formation at a point: the geology polygons, loaded only for a cell question ----

type Ring = number[][];
type Shape = { code: number; bbox: [number, number, number, number]; polygons: Ring[][] };
const shapes = cached(() =>
  fetchJson<{ features: Feature<Polygon | MultiPolygon, { legend_code: number }>[] }>(DATA_URL.geology, 'geology.geojson did not load').then((fc) =>
    fc.features.map((f): Shape => {
      const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
      const xs = polygons.flatMap((p) => p[0].map((c) => c[0]));
      const ys = polygons.flatMap((p) => p[0].map((c) => c[1]));
      return { code: f.properties.legend_code, bbox: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], polygons };
    }),
  ),
);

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
  for (const s of await shapes()) {
    const [x0, y0, x1, y1] = s.bbox;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    // Inside the outer ring and outside every hole.
    if (s.polygons.some((p) => inRing(p[0], lon, lat) && !p.slice(1).some((h) => inRing(h, lon, lat)))) return s.code;
  }
  return null;
}

export type SelectedCell = { lon: number; lat: number; cell: Cell };

// Gemini Nano tends to answer French questions in English, despite the system prompt.
// Function words, not accents: English questions name Largentière and Ardèche too.
const FRENCH = /(?:^|[\s'’-])(?:le|la|les|des|du|une?|où|quels?|quelles?|est|sont|dans|trouve|pourquoi|combien|montre)(?=[\s?!.,'’-]|$)/i;
const inFrench = (user: string, question: string) => (FRENCH.test(question) ? `${user}\n\nRéponds en français.` : user);

/** The model answering in this browser: Chrome's built-in model, or Gemma 4 E2B. */
export type LocalModel = { kind: 'chrome'; model: ChromeModel } | { kind: 'gemma'; model: BrowserModel };

export const localModelLabel = (m: LocalModel) => (m.kind === 'chrome' ? CHROME_LABEL : MODEL_LABEL);

export async function askInBrowser(
  local: LocalModel, question: string, legend: Map<number, LegendEntry>, boreholes: Borehole[], sites: SiteFeature[],
  selected: SelectedCell | null, onAnswerText: (text: string) => void,
): Promise<AskResult> {
  const data = await askData(legend, boreholes, sites);
  const picked = selected && { ...selected.cell, lon: selected.lon, lat: selected.lat, formation: await formationAt(selected.lon, selected.lat) };
  let streamed = '';
  return ask(
    data,
    local.kind === 'chrome'
      ? // Gemini Nano plans well only with its reply held to the plan schema.
        (system, user, step) =>
          step === 'plan'
            ? local.model.chat(system, user, undefined, PLAN_SCHEMA)
            : local.model.chat(system, inFrench(user, question), onAnswerText)
      : (system, user, step) =>
          local.model.chat(system, user, MAX_NEW[step], step === 'answer' ? (t) => onAnswerText((streamed += t)) : undefined),
    localModelLabel(local),
    question,
    picked,
  );
}
