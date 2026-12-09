import { describe, expect, it } from 'vitest';
import type { GeologyFeature } from './data';
import { type Box, distanceM, indexGeology, type Ring } from './geometry';
import { formatDistance, formationsNearby, locateFix } from './locate';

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
const poly = (code: number, ...rings: Ring[]) => feature(code, { type: 'Polygon', coordinates: rings });

// Two formations side by side at 4.29–4.30 E: 1 to the west, 2 to the east, with a hole in 1
// filled by 3.
const side = indexGeology([
  poly(1, square(4.28, 44.5, 4.29, 44.51), square(4.284, 44.504, 4.286, 44.506)),
  poly(2, square(4.29, 44.5, 4.3, 44.51)),
  poly(3, square(4.284, 44.504, 4.286, 44.506)),
]);

describe('formationsNearby', () => {
  it('lists the neighbour within the accuracy radius', () => {
    // About 40 m west of the 4.29 contact.
    expect(formationsNearby(side, 4.2895, 44.502, 60, 1)).toEqual([2]);
  });
  it('is empty well inside one formation', () => {
    expect(formationsNearby(side, 4.295, 44.505, 20, 2)).toEqual([]);
  });

  // Audit M8: 24 points on two rings missed narrow bands between the samples (13 of 60 real sites).
  describe('a band 20 m wide', () => {
    // A 20 m north-south band at 4.3039 E (about 250 m east of the point at 4.3005), 400 m long.
    const mid = 44.5;
    const lon0 = 4.3;
    const bandLon = lon0 + 250 / (111_195 * Math.cos((mid * Math.PI) / 180));
    const half = 10 / (111_195 * Math.cos((mid * Math.PI) / 180));
    const band = indexGeology([poly(9, square(bandLon - half, mid - 0.002, bandLon + half, mid + 0.002)), poly(1, square(4.29, 44.49, 4.3002, 44.51))]);
    it('is found within 300 m, whatever the bearing between sample points', () => {
      expect(formationsNearby(band, lon0, mid, 300, 1)).toEqual([9]);
      // Shifted north-south so the band lies between where 30-degree samples would fall.
      for (let dy = 0; dy <= 0.0016; dy += 0.0002) expect(formationsNearby(band, lon0, mid + dy, 300, 1)).toEqual([9]);
    });
    it('is not found beyond its distance', () => {
      expect(formationsNearby(band, lon0, mid, 200, 1)).toEqual([]);
    });
  });

  it('never misses a polygon whose corner pokes into the circle', () => {
    // A diamond whose south tip is 90 m from the point: no ring sample lands in it.
    const tip = 44.5 + 90 / 111_195;
    const diamond: Ring = [
      [4.3, tip],
      [4.3003, tip + 0.001],
      [4.3, tip + 0.002],
      [4.2997, tip + 0.001],
      [4.3, tip],
    ];
    expect(formationsNearby(indexGeology([poly(7, diamond)]), 4.3, 44.5, 100, null)).toEqual([7]);
  });
});

describe('locateFix (audit H2)', () => {
  // An L-shaped mapped area: the bounding box (4.2–4.4, 44.4–44.6) is half empty.
  const L: Ring = [
    [4.2, 44.4],
    [4.4, 44.4],
    [4.4, 44.45],
    [4.25, 44.45],
    [4.25, 44.6],
    [4.2, 44.6],
    [4.2, 44.4],
  ];
  const l = indexGeology([poly(5, L)]);
  const box: Box = [4.2, 44.4, 4.4, 44.6];

  it('is on the map under a formation', () => {
    const h = locateFix(l, { lon: 4.22, lat: 44.5, accuracy: 20 });
    expect(h).toMatchObject({ code: 5, awayM: 0, mapped: true });
  });
  it('is off the map in the empty corner of the bounding box', () => {
    const h = locateFix(l, { lon: 4.35, lat: 44.55, accuracy: 20 });
    expect(h.code).toBeNull();
    expect(h.mapped).toBe(false);
    expect(h.nearby).toEqual([]);
    // 0.1 degrees of latitude (about 11 km) above the arm, 0.1 deg of longitude east of the other.
    expect(h.awayM).toBeGreaterThan(5000);
  });
  it('is mapped, with its neighbours, when the fix is just outside but within its accuracy', () => {
    const h = locateFix(l, { lon: 4.2505, lat: 44.55, accuracy: 300 }); // about 40 m east of the arm
    expect(h.code).toBeNull();
    expect(h.awayM).toBeGreaterThan(30);
    expect(h.awayM).toBeLessThan(60);
    expect(h.nearby).toEqual([5]);
    expect(h.mapped).toBe(true);
  });
  it('searches only 300 m around a coarse fix', () => {
    expect(locateFix(l, { lon: 4.22, lat: 44.5, accuracy: 5000 }).reach).toBe(300);
  });
  it('tells empty from mapped on a grid over the bounding box: no point outside has distance 0', () => {
    let outside = 0;
    for (let i = 0; i <= 20; i++) {
      for (let j = 0; j <= 20; j++) {
        const lon = box[0] + ((box[2] - box[0]) * i) / 20;
        const lat = box[1] + ((box[3] - box[1]) * j) / 20;
        const h = locateFix(l, { lon, lat, accuracy: 10 });
        if (h.code === null && !h.mapped) {
          outside++;
          expect(h.awayM).toBeGreaterThan(0);
        }
      }
    }
    // The bounding box alone would have called every one of these inside.
    expect(outside).toBeGreaterThan(100);
  });
  it('measures a far-away fix from the nearest polygon', () => {
    const h = locateFix(l, { lon: 2.35, lat: 48.85, accuracy: 30 }); // Paris
    expect(h.mapped).toBe(false);
    expect(h.awayM).toBeCloseTo(distanceM(2.35, 48.85, 4.25, 44.6), -4);
  });
});

describe('formatDistance (audit L8)', () => {
  it('uses metres under a kilometre, not "about 0.0 km"', () => {
    expect(formatDistance(0)).toBe('0 m');
    expect(formatDistance(0.3)).toBe('1 m');
    expect(formatDistance(42.4)).toBe('42 m');
    expect(formatDistance(999.4)).toBe('999 m');
  });
  it('uses kilometres from a kilometre', () => {
    expect(formatDistance(999.6)).toBe('1.0 km');
    expect(formatDistance(1500)).toBe('1.5 km');
    expect(formatDistance(12_400)).toBe('12 km');
    expect(formatDistance(1_234_000)).toBe('1,234 km');
  });
});
