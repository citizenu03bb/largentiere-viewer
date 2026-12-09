import { describe, expect, it } from 'vitest';
import type { GeologyFeature } from './data';
import { distanceM, distanceToBoxM, formationAt, formationsNearby, indexGeology } from './locate';

const square = (x0: number, y0: number, x1: number, y1: number) => [
  [x0, y0],
  [x1, y0],
  [x1, y1],
  [x0, y1],
  [x0, y0],
];
const feature = (code: number, geometry: GeologyFeature['geometry']): GeologyFeature => ({
  type: 'Feature',
  geometry,
  properties: { legend_code: code, notation: null, sheet: 1 },
});

// Two formations side by side at 4.29–4.30 E: 1 to the west, 2 to the east, with a hole in 1
// filled by 3 (a MultiPolygon).
const index = indexGeology([
  feature(1, { type: 'Polygon', coordinates: [square(4.28, 44.5, 4.29, 44.51), square(4.284, 44.504, 4.286, 44.506)] }),
  feature(2, { type: 'Polygon', coordinates: [square(4.29, 44.5, 4.3, 44.51)] }),
  feature(3, { type: 'MultiPolygon', coordinates: [[square(4.284, 44.504, 4.286, 44.506)]] }),
]);

describe('formationAt', () => {
  it('finds the polygon a point is in', () => {
    expect(formationAt(index, 4.282, 44.502)).toBe(1);
    expect(formationAt(index, 4.295, 44.505)).toBe(2);
  });
  it('skips holes and finds what fills them', () => {
    expect(formationAt(index, 4.285, 44.505)).toBe(3);
  });
  it('returns null where nothing is mapped', () => {
    expect(formationAt(index, 5, 45)).toBeNull();
  });
});

describe('formationsNearby', () => {
  it('lists the neighbour within the accuracy radius', () => {
    // About 40 m west of the 4.29 contact.
    expect(formationsNearby(index, 4.2895, 44.502, 60, 1)).toEqual([2]);
  });
  it('is empty well inside one formation', () => {
    expect(formationsNearby(index, 4.295, 44.505, 20, 2)).toEqual([]);
  });
});

describe('distances', () => {
  it('measures great-circle distance', () => {
    // One degree of latitude is about 111 km.
    expect(distanceM(4.3, 44, 4.3, 45) / 1000).toBeCloseTo(111.2, 0);
  });
  it('is zero inside the box and measures to its edge outside', () => {
    const box: [number, number, number, number] = [3.86, 44.26, 4.89, 45.37];
    expect(distanceToBoxM(box, 4.3, 44.5)).toBe(0);
    expect(distanceToBoxM(box, 4.3, 43.26) / 1000).toBeCloseTo(111.2, 0);
  });
});
