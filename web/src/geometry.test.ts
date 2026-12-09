import { describe, expect, it } from 'vitest';
import type { GeologyFeature } from './data';
import {
  distanceM,
  distanceToBoxM,
  distanceToGeologyM,
  distanceToPolygonM,
  distanceToRingM,
  formationAt,
  formationsWithin,
  inPolygon,
  inRing,
  indexGeology,
  type Ring,
} from './geometry';

const square = (x0: number, y0: number, x1: number, y1: number): Ring => [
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

// Shapes like the geology's: a concave jagged contour (a valley cut into a plateau) and a C
// that opens to the east around a pocket of another formation.
const VALLEY: Ring = [
  [4.2, 44.5],
  [4.26, 44.495],
  [4.3, 44.51],
  [4.31, 44.53],
  [4.345, 44.52], // a spur
  [4.36, 44.55],
  [4.27, 44.56],
  [4.24, 44.535],
  [4.215, 44.54],
  [4.2, 44.5],
];
const C_SHAPE: Ring = [
  [4.4, 44.5],
  [4.46, 44.5],
  [4.46, 44.52],
  [4.42, 44.52],
  [4.42, 44.54],
  [4.46, 44.54],
  [4.46, 44.56],
  [4.4, 44.56],
  [4.4, 44.5],
];
const HOLE = square(4.405, 44.505, 4.415, 44.515);

const features = [
  feature(1, { type: 'Polygon', coordinates: [VALLEY] }),
  feature(2, { type: 'Polygon', coordinates: [C_SHAPE, HOLE] }),
  feature(3, { type: 'MultiPolygon', coordinates: [[square(4.405, 44.505, 4.415, 44.515)], [square(4.5, 44.5, 4.51, 44.51)]] }),
];
const index = indexGeology(features);

describe('inRing', () => {
  it('follows a concave contour, not its bounding box', () => {
    expect(inRing(VALLEY, 4.28, 44.53)).toBe(true);
    expect(inRing(VALLEY, 4.35, 44.53)).toBe(false); // in the bbox, beside the spur
    expect(inRing(VALLEY, 4.41, 44.53)).toBe(false);
    expect(inRing(C_SHAPE, 4.44, 44.53)).toBe(false); // the mouth of the C
    expect(inRing(C_SHAPE, 4.41, 44.53)).toBe(true);
  });

  // Shapely's polygon.contains(point) is false on the boundary: so is ours (audit L6).
  it('puts every vertex of real-looking shapes outside, like Shapely .contains', () => {
    for (const ring of [VALLEY, C_SHAPE, HOLE]) for (const [x, y] of ring) expect(inRing(ring, x, y)).toBe(false);
  });
  it('puts edge midpoints outside, on and off the axes', () => {
    // Coordinates exact in binary, so the midpoints lie exactly on the edges.
    const diamond: Ring = [[0, 2], [2, 0], [4, 2], [2, 4], [0, 2]];
    const rings = [square(0, 0, 1, 1), diamond, [[0, 0], [8, 0], [8, 4], [4, 2], [0, 4], [0, 0]]];
    for (const ring of rings) {
      for (let i = 0; i < ring.length - 1; i++) {
        const mid = [(ring[i][0] + ring[i + 1][0]) / 2, (ring[i][1] + ring[i + 1][1]) / 2];
        expect(inRing(ring, mid[0], mid[1])).toBe(false);
      }
    }
  });
  it('still counts points a hair inside the boundary as inside', () => {
    expect(inRing(square(0, 0, 1, 1), 1 - 1e-9, 0.5)).toBe(true);
    expect(inRing(square(0, 0, 1, 1), 0.5, 1e-9)).toBe(true);
  });
  it('handles a point level with a vertex of the ring', () => {
    // The ray from (4.3, 44.51) runs through the vertex (4.3, 44.51) of VALLEY: on the boundary.
    expect(inRing(VALLEY, 4.3, 44.51)).toBe(false);
    // Level with a vertex but off the boundary.
    expect(inRing(VALLEY, 4.25, 44.51)).toBe(true);
    expect(inRing(VALLEY, 4.33, 44.51)).toBe(false);
  });
});

describe('inPolygon', () => {
  it('excludes holes, and their boundary', () => {
    expect(inPolygon([C_SHAPE, HOLE], 4.41, 44.51)).toBe(false);
    expect(inPolygon([C_SHAPE, HOLE], 4.405, 44.51)).toBe(false); // on the hole's edge
    expect(inPolygon([C_SHAPE, HOLE], 4.4025, 44.51)).toBe(true);
  });
});

describe('formationAt', () => {
  it('finds the polygon a point is in, a MultiPolygon part included', () => {
    expect(formationAt(index, 4.28, 44.53)).toBe(1);
    expect(formationAt(index, 4.4025, 44.51)).toBe(2);
    expect(formationAt(index, 4.505, 44.505)).toBe(3);
  });
  it('finds what fills a hole', () => {
    expect(formationAt(index, 4.41, 44.51)).toBe(3);
  });
  it('returns null in a bbox but outside the shape, off the map, and on an edge', () => {
    expect(formationAt(index, 4.44, 44.53)).toBeNull(); // the mouth of the C
    expect(formationAt(index, 5, 45)).toBeNull();
    expect(formationAt(index, 4.4, 44.53)).toBeNull(); // the C's west edge
  });
});

describe('distances', () => {
  it('measures great-circle distance', () => {
    expect(distanceM(4.3, 44, 4.3, 45) / 1000).toBeCloseTo(111.2, 0);
  });
  it('is zero inside a box and measures to its edge outside', () => {
    const box: [number, number, number, number] = [3.86, 44.26, 4.89, 45.37];
    expect(distanceToBoxM(box, 4.3, 44.5)).toBe(0);
    expect(distanceToBoxM(box, 4.3, 43.26) / 1000).toBeCloseTo(111.2, 0);
  });
  it('measures to the nearest edge of a ring, mid-segment and at a vertex', () => {
    const r = square(4.3, 44.5, 4.31, 44.51);
    // 0.001 degrees of latitude below the south edge: about 111 m.
    expect(distanceToRingM(r, 4.305, 44.499)).toBeCloseTo(111.2, 0);
    // Diagonally off the SW corner: the corner is the nearest point.
    const corner = distanceToRingM(r, 4.299, 44.499);
    expect(corner).toBeCloseTo(distanceM(4.299, 44.499, 4.3, 44.5), 0);
    expect(distanceToRingM(r, 4.305, 44.5)).toBeCloseTo(0, 6);
  });
  it('is zero inside a polygon, and to a hole when in it', () => {
    expect(distanceToPolygonM([C_SHAPE, HOLE], 4.4025, 44.51)).toBe(0);
    // In the hole, 0.002 degrees (about 160 m) from its west edge, nearest to the hole's.
    expect(distanceToPolygonM([C_SHAPE, HOLE], 4.407, 44.51)).toBeCloseTo(distanceM(4.407, 44.51, 4.405, 44.51), 0);
  });
  it('measures to the nearest polygon of the whole geology, and 0 under one', () => {
    expect(distanceToGeologyM(index, 4.28, 44.53)).toBe(0);
    // Mouth of the C, 0.02 degrees (about 1.6 km) from its west arm.
    expect(distanceToGeologyM(index, 4.44, 44.53)).toBeGreaterThan(900);
    expect(distanceToGeologyM(index, 2.35, 48.85) / 1000).toBeGreaterThan(400); // Paris
    expect(distanceToGeologyM([], 4, 44)).toBe(Infinity);
  });
});

describe('formationsWithin', () => {
  it('lists each formation once, nearest first', () => {
    // On the C's inner edge: the C itself at 0, the pocket formation 3 about 80 m away across the hole's rim.
    expect(formationsWithin(index, 4.4025, 44.51, 400)).toEqual([2, 3]);
  });
  it('is empty when nothing is in reach', () => {
    expect(formationsWithin(index, 4.44, 44.53, 100)).toEqual([]);
  });
});
