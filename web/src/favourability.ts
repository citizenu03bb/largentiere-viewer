// Expert-weighted favourability for Largentière-type Pb-Zn (see docs/prospectivity.md).
// The pipeline writes a colour image for the map and an evidence image that packs the
// three layers per cell, so the app can explain any cell it is asked about.

export type FavourabilityMeta = {
  bounds: [number, number, number, number]; // west, south, east, north (degrees, Web Mercator image)
  weights: { host: number; contact: number; faults: number };
  contact_reach_m: number;
  fault_reach_m: number;
  classes: { top: number; label: string; color: [number, number, number]; min_score: number }[];
  score_quantiles: number[]; // score at each 0.1% of map area, ascending
  test: {
    sites_on_trias: number; // deposits on a Trias polygon (pre-registered set A)
    sites_in_trias_cells: number; // those whose 100 m cell is Trias: the within-Trias AUC is computed on these
    within_trias_auc: number;
    within_trias_auc_ci90: [number, number];
    within_trias_auc_ci90_clustered?: [number, number]; // deposits within 5 km resampled together
    within_trias_clusters?: number;
  };
};

export type Evidence = { width: number; height: number; pixels: Uint8ClampedArray };

export type Cell = {
  trias: boolean;
  contact: number; // 0-1 membership
  faults: number; // 0-1 membership
  score: number;
  top: number; // share of the map area scored at least as high, 0-1
  className: string | null;
};

export const FAVOURABILITY_URL = {
  meta: `${import.meta.env.BASE_URL}data/favourability.json`,
  image: `${import.meta.env.BASE_URL}data/favourability.png`,
  evidence: `${import.meta.env.BASE_URL}data/evidence.png`,
} as const;

export async function loadEvidence(url: string): Promise<Evidence> {
  const blob = await (await fetch(url)).blob();
  // No colour management or premultiplication: the channels are data, not colours.
  const bitmap = await createImageBitmap(blob, { colorSpaceConversion: 'none', premultiplyAlpha: 'none' });
  const canvas = new OffscreenCanvas(bitmap.width, bitmap.height);
  const ctx = canvas.getContext('2d', { willReadFrequently: true });
  if (!ctx) throw new Error('No 2D canvas');
  ctx.drawImage(bitmap, 0, 0);
  return { width: bitmap.width, height: bitmap.height, pixels: ctx.getImageData(0, 0, bitmap.width, bitmap.height).data };
}

const mercatorY = (lat: number) => {
  const r = (lat * Math.PI) / 180;
  return Math.log(Math.tan(Math.PI / 4 + r / 2));
};

/** Share of map area whose score is at least `score`, from the 0.1% quantile table. */
export function topShare(score: number, quantiles: number[]): number {
  let below = 0;
  while (below < quantiles.length && quantiles[below] < score) below++;
  return Math.max(0, 1 - below / (quantiles.length - 1)); // a score above the top quantile is in the top 0%
}

export function cellAt(meta: FavourabilityMeta, ev: Evidence, lon: number, lat: number): Cell | null {
  const [west, south, east, north] = meta.bounds;
  const u = (lon - west) / (east - west);
  const v = (mercatorY(north) - mercatorY(lat)) / (mercatorY(north) - mercatorY(south));
  if (u < 0 || u >= 1 || v < 0 || v >= 1) return null;
  const i = (Math.floor(v * ev.height) * ev.width + Math.floor(u * ev.width)) * 4;
  const r = ev.pixels[i];
  if (r === 0) return null; // off the Ardèche map
  const trias = r === 255;
  const contact = ev.pixels[i + 1] / 255;
  const faults = ev.pixels[i + 2] / 255;
  const w = meta.weights;
  const score = w.host * (trias ? 1 : 0) + w.contact * contact + w.faults * faults;
  const cls = meta.classes.find((c) => score >= c.min_score && score > 0);
  return { trias, contact, faults, score, top: topShare(score, meta.score_quantiles), className: cls?.label ?? null };
}

/** "AUC 0.74, 90% interval 0.61–0.86, or 0.64–0.88 counting deposits within 5 km of each other as 4 groups" */
export function testInterval(test: FavourabilityMeta['test']): string {
  const text = `AUC ${test.within_trias_auc}, 90% interval ${test.within_trias_auc_ci90.join('–')}`;
  const clustered = test.within_trias_auc_ci90_clustered;
  return clustered
    ? `${text}, or ${clustered.join('–')} counting deposits within 5 km of each other as ${test.within_trias_clusters} groups`
    : text;
}
