import type { Position } from 'geojson';
import type { GeologyFeature } from './data';

/** A polygon's rings (outer first, then holes) and its bounding box, for quick lookups. */
type Indexed = { code: number; rings: Position[][]; box: [number, number, number, number] };
export type GeologyIndex = Indexed[];

/** Splits the geology into single polygons with their bounding boxes. */
export function indexGeology(features: GeologyFeature[]): GeologyIndex {
  const out: GeologyIndex = [];
  const add = (code: number, rings: Position[][]) => {
    const box: Indexed['box'] = [Infinity, Infinity, -Infinity, -Infinity];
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

/** Even-odd ray casting against one ring. */
function inRing(ring: Position[], x: number, y: number): boolean {
  let inside = false;
  for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
    const [xi, yi] = ring[i];
    const [xj, yj] = ring[j];
    if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
  }
  return inside;
}

/** Legend code of the formation mapped at a point, or null where nothing is mapped. */
export function formationAt(index: GeologyIndex, lon: number, lat: number): number | null {
  for (const p of index) {
    const [x0, y0, x1, y1] = p.box;
    if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
    if (!inRing(p.rings[0], lon, lat)) continue;
    if (p.rings.slice(1).some((hole) => inRing(hole, lon, lat))) continue;
    return p.code;
  }
  return null;
}

const EARTH_RADIUS_M = 6_371_000;
const rad = (deg: number) => (deg * Math.PI) / 180;

/** Great-circle distance in metres. */
export function distanceM(lon1: number, lat1: number, lon2: number, lat2: number): number {
  const a = Math.sin(rad(lat2 - lat1) / 2) ** 2 + Math.cos(rad(lat1)) * Math.cos(rad(lat2)) * Math.sin(rad(lon2 - lon1) / 2) ** 2;
  return 2 * EARTH_RADIUS_M * Math.asin(Math.sqrt(a));
}

/** Distance in metres from a point to a [minLon, minLat, maxLon, maxLat] box; 0 inside it. */
export function distanceToBoxM([x0, y0, x1, y1]: [number, number, number, number], lon: number, lat: number): number {
  const cx = Math.min(Math.max(lon, x0), x1);
  const cy = Math.min(Math.max(lat, y0), y1);
  return cx === lon && cy === lat ? 0 : distanceM(lon, lat, cx, cy);
}

/** A point `metres` away from (lon, lat) on a bearing in degrees (flat-earth step, fine below a few km). */
function offsetPoint(lon: number, lat: number, metres: number, bearing: number): [number, number] {
  const dLat = (metres * Math.cos(rad(bearing))) / EARTH_RADIUS_M;
  const dLon = (metres * Math.sin(rad(bearing))) / (EARTH_RADIUS_M * Math.cos(rad(lat)));
  return [lon + (dLon * 180) / Math.PI, lat + (dLat * 180) / Math.PI];
}

/**
 * Formations other than `here` met within `radius` metres of the point: what the reading
 * could also be, given the fix's accuracy. Samples two rings of 12 points.
 */
export function formationsNearby(index: GeologyIndex, lon: number, lat: number, radius: number, here: number | null): number[] {
  const found = new Set<number>();
  for (const r of [radius / 2, radius]) {
    for (let b = 0; b < 360; b += 30) {
      const [x, y] = offsetPoint(lon, lat, r, b);
      const code = formationAt(index, x, y);
      if (code !== null && code !== here) found.add(code);
    }
  }
  return [...found];
}
