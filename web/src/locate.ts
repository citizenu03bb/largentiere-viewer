// "Where am I": the formation under a position fix, the others within its accuracy, and how far
// the fix is from the mapped area. The geometry itself lives in geometry.ts.
import { distanceToGeologyM, formationAt, formationsWithin, type GeologyIndex } from './geometry';

// Beyond this, a fix comes from Wi-Fi or the network rather than GPS.
export const COARSE_FIX_M = 500;
export const NEARBY_MAX_M = 300;

export type Here = {
  /** Legend code of the formation under the fix, or null where nothing is mapped. */
  code: number | null;
  /** Radius in metres within which `nearby` was searched. */
  reach: number;
  /** Other formations within `reach` of the fix, nearest first. */
  nearby: number[];
  /** Metres from the fix to the nearest mapped polygon; 0 when a formation is under it. */
  awayM: number;
  /** Whether the fix, given its accuracy, can be on the map: a formation under it or within `reach`. */
  mapped: boolean;
};

/**
 * Formations other than `here` within `radius` metres of the point: what the reading could also
 * be, given the fix's accuracy. Exact point-to-polygon distances, nearest first.
 */
export function formationsNearby(index: GeologyIndex, lon: number, lat: number, radius: number, here: number | null): number[] {
  return formationsWithin(index, lon, lat, radius).filter((code) => code !== here);
}

/**
 * Where a fix is on the geology. "Inside Ardèche" means a formation is mapped under it: the
 * department's bounding box would count about half of the neighbouring departments' ground as inside.
 * Coarse fixes are only searched nearby: a network fix's kilometre radius would list half the map.
 */
export function locateFix(index: GeologyIndex, fix: { lon: number; lat: number; accuracy: number }): Here {
  const code = formationAt(index, fix.lon, fix.lat);
  const reach = Math.min(fix.accuracy, NEARBY_MAX_M);
  const nearby = formationsNearby(index, fix.lon, fix.lat, reach, code);
  const awayM = code === null ? distanceToGeologyM(index, fix.lon, fix.lat) : 0;
  return { code, reach, nearby, awayM, mapped: code !== null || nearby.length > 0 };
}

/** A distance for people: metres below a kilometre (never "about 0.0 km"), kilometres above. */
export function formatDistance(m: number): string {
  if (m < 999.5) return `${m > 0 ? Math.max(1, Math.round(m)) : 0} m`;
  const km = m / 1000;
  return `${km < 10 ? km.toFixed(1) : Math.round(km).toLocaleString('en')} km`;
}
