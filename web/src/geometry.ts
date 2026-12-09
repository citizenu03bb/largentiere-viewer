// Point-in-polygon and distances on the geology, shared by "where am I" (locate.ts) and the
// formation under a selected cell (ask/browserAsk.ts). Coordinates are [lon, lat] in degrees.
import type { Position } from 'geojson';
import type { GeologyFeature } from './data';

export type Box = [number, number, number, number]; // minLon, minLat, maxLon, maxLat
export type Ring = Position[];

/** A polygon's rings (outer first, then holes) and the bounding box of its outer ring. */
export type IndexedPolygon = { code: number; rings: Ring[]; box: Box };
export type GeologyIndex = IndexedPolygon[];

/** Splits the geology into single polygons with their bounding boxes. */
export function indexGeology(features: GeologyFeature[]): GeologyIndex {
  const out: GeologyIndex = [];
  const add = (code: number, rings: Ring[]) => {
    const box: Box = [Infinity, Infinity, -Infinity, -Infinity];
    for (const [x, y] of rings[0] ?? []) {
      if (x < box[0]) box[0] = x;
      if (y < box[1]) box[1] = y;
      if (x > box[2]) box[2] = x;
      if (y > box[3]) box[3] = y;
    }
    out.push({ code, rings, box });
  };
  for (const f of features) {
    const g = f.geometry;
    if (g.type === 'Polygon') add(f.properties.legend_code, g.coordinates);
    else if (g.type === 'MultiPolygon') for (const p of g.coordinates) add(f.properties.legend_code, p);
  }
  return out;
}

/** Where a point is relative to a ring. */
export type Where = 'outside' | 'boundary' | 'inside';

/** On the segment a-b exactly (the cross product is zero) and between its ends. */
function onSegment(ax: number, ay: number, bx: number, by: number, x: number, y: number): boolean {
  if (x < Math.min(ax, bx) || x > Math.max(ax, bx) || y < Math.min(ay, by) || y > Math.max(ay, by)) return false;
  return (bx - ax) * (y - ay) === (by - ay) * (x - ax);
}

/** Even-odd ray casting against one ring, telling apart a point on its vertices or edges. */
export function locate(ring: Ring, x: number, y: number): Where {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (onSegment(xi, yi, xj, yj, x, y)) return 'boundary';
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside ? 'inside' : 'outside';
}

/**
 * Whether a point is strictly inside a ring, with Shapely's `.contains` semantics: a point on a
 * vertex or an edge is outside. (A polygon never "contains" a point of its own boundary, and
 * the Python engine uses `.contains`.)
 */
export function inRing(ring: Ring, x: number, y: number): boolean {
  return locate(ring, x, y) === 'inside';
}

/** Strictly inside the outer ring and outside every hole, whose boundary also counts as outside. */
export function inPolygon(rings: Ring[], x: number, y: number): boolean {
  if (!inRing(rings[0], x, y)) return false;
  for (let k = 1; k < rings.length; k++) if (locate(rings[k], x, y) !== 'outside') return false;
  return true;
}

/** Legend code of the formation mapped at a point, or null where nothing is mapped. */
export function formationAt(index: GeologyIndex, lon: number, lat: number): number | null {
  for (const p of index) {
    const [x0, y0, x1, y1] = p.box;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    if (inPolygon(p.rings, lon, lat)) return p.code;
  }
  return null;
}

// ---- distances ----

const EARTH_RADIUS_M = 6_371_000;
const rad = (deg: number) => (deg * Math.PI) / 180;
const M_PER_DEG = rad(1) * EARTH_RADIUS_M;

/** Great-circle distance in metres. */
export function distanceM(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const a = Math.sin(rad(lat2 - lat1) / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(rad(lon2 - lon1) / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.sqrt(a));
}

/** Distance in metres from a point to a box; 0 inside it. A lower bound of the distance to what the box holds. */
export function distanceToBoxM([x0, y0, x1, y1]: Box, lon: number, lat: number): number {
  const cx = Math.min(Math.max(lon, x0), x1);
  const cy = Math.min(Math.max(lat, y0), y1);
  return cx === lon && cy === lat ? 0 : distanceM(lon, lat, cx, cy);
}

/**
 * Distance in metres from a point to the nearest edge of a ring: exact point-to-segment
 * distances in a local flat projection centred on the point (accurate to well under a metre
 * over the few kilometres this is used for).
 */
export function distanceToRingM(ring: Ring, lon: number, lat: number): number {
  const kx = M_PER_DEG * Math.cos(rad(lat));
  let best = Infinity;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const ax = (ring[j][0] - lon) * kx;
    const ay = (ring[j][1] - lat) * M_PER_DEG;
    const bx = (ring[i][0] - lon) * kx;
    const by = (ring[i][1] - lat) * M_PER_DEG;
    const dx = bx - ax;
    const dy = by - ay;
    const len2 = dx * dx + dy * dy;
    // Where the point's projection falls on the segment, held to its ends.
    const t = len2 === 0 ? 0 : Math.min(1, Math.max(0, -(ax * dx + ay * dy) / len2));
    const d = Math.hypot(ax + t * dx, ay + t * dy);
    if (d < best) best = d;
  }
  return best;
}

/** Distance in metres from a point to a polygon: 0 on or inside it, else to its nearest edge (a hole's included). */
export function distanceToPolygonM(rings: Ring[], lon: number, lat: number): number {
  if (inPolygon(rings, lon, lat)) return 0;
  let best = Infinity;
  for (const ring of rings) best = Math.min(best, distanceToRingM(ring, lon, lat));
  return best;
}

/** Distance in metres to the nearest mapped polygon (0 under a formation); Infinity with no geology. */
export function distanceToGeologyM(index: GeologyIndex, lon: number, lat: number): number {
  let best = Infinity;
  for (const p of index) {
    // The box is a lower bound: skip polygons that cannot beat the best so far.
    if (distanceToBoxM(p.box, lon, lat) >= best) continue;
    const d = distanceToPolygonM(p.rings, lon, lat);
    if (d < best) best = d;
    if (best === 0) break;
  }
  return best;
}

/** Codes of the formations within `radius` metres of a point, nearest first. */
export function formationsWithin(index: GeologyIndex, lon: number, lat: number, radius: number): number[] {
  // The box prefilter: a degree box slightly wider than the radius.
  const dLat = radius / M_PER_DEG;
  const dLon = radius / (M_PER_DEG * Math.max(Math.cos(rad(lat)), 1e-6));
  const nearest = new Map<number, number>();
  for (const p of index) {
    const [x0, y0, x1, y1] = p.box;
    if (lon < x0 - dLon || lon > x1 + dLon || lat < y0 - dLat || lat > y1 + dLat) continue;
    const d = distanceToPolygonM(p.rings, lon, lat);
    if (d <= radius && d < (nearest.get(p.code) ?? Infinity)) nearest.set(p.code, d);
  }
  return [...nearest.entries()].sort((a, b) => a[1] - b[1] || a[0] - b[0]).map(([code]) => code);
}
