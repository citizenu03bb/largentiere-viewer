#!/usr/bin/env node
/**
 * Deterministic Wave 2 verification for web/ feature/locate-me, fitBox mobile crash,
 * locate.formationAt parity, and exact HEAD f5c71d4 App.tsx line numbers.
 *
 * Run strictly offline and read-only from repo root:
 *   node docs/review/verify_wave2_locate.mjs
 *
 * Outputs:
 *   docs/review/artifacts/m4_wave2_locate.json
 */

import assert from 'node:assert/strict';
import { mkdirSync, readFileSync, rmSync, writeFileSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '../..');
const WEB_DIR = path.join(ROOT, 'web');
const DATA_DIR = path.join(WEB_DIR, 'public/data');
const ARTIFACTS_DIR = path.join(ROOT, 'docs/review/artifacts');
const OUT_JSON = path.join(ARTIFACTS_DIR, 'm4_wave2_locate.json');

const EARTH_RADIUS_M = 6_371_000;
const rad = (deg) => (deg * Math.PI) / 180;
function offsetPoint(lon, lat, metres, bearing) {
  const dLat = (metres * Math.cos(rad(bearing))) / EARTH_RADIUS_M;
  const dLon = (metres * Math.sin(rad(bearing))) / (EARTH_RADIUS_M * Math.cos(rad(lat)));
  return [lon + (dLon * 180) / Math.PI, lat + (dLat * 180) / Math.PI];
}

async function main() {
  mkdirSync(ARTIFACTS_DIR, { recursive: true });
  const viteCacheDir = path.join(tmpdir(), `vite-wave2-locate-${process.pid}`);
  const { createServer } = await import(path.join(WEB_DIR, 'node_modules/vite/dist/node/index.js'));
  const vite = await createServer({
    root: WEB_DIR,
    cacheDir: viteCacheDir,
    server: { middlewareMode: true },
    appType: 'custom',
    logLevel: 'silent',
    optimizeDeps: { noDiscovery: true },
  });

  try {
    const locateMod = await vite.ssrLoadModule('/src/locate.ts');
    const deckCore = await vite.ssrLoadModule('@deck.gl/core');
    const { indexGeology, formationAt, distanceToBoxM, formationsNearby } = locateMod;
    const { WebMercatorViewport } = deckCore;

    const meta = JSON.parse(readFileSync(path.join(DATA_DIR, 'metadata.json'), 'utf8'));
    const geology = JSON.parse(readFileSync(path.join(DATA_DIR, 'geology.geojson'), 'utf8'));
    const boreholes = JSON.parse(readFileSync(path.join(DATA_DIR, 'boreholes.json'), 'utf8'));
    const sitesGeo = JSON.parse(readFileSync(path.join(DATA_DIR, 'mineral_sites.geojson'), 'utf8'));
    const askIndex = JSON.parse(readFileSync(path.join(DATA_DIR, 'ask_index.json'), 'utf8'));

    const geologyIndex = indexGeology(geology.features);
    const [x0, y0, x1, y1] = meta.bounds_wgs84;

    // 1. 21x21 grid inside meta.bounds_wgs84 -> 220/441 null formation with awayM === 0
    let grid21NullZeroAway = 0;
    const grid21Total = 21 * 21;
    for (let ix = 0; ix < 21; ix++) {
      const lon = x0 + (ix / 20) * (x1 - x0);
      for (let iy = 0; iy < 21; iy++) {
        const lat = y0 + (iy / 20) * (y1 - y0);
        const code = formationAt(geologyIndex, lon, lat);
        const awayM = code === null ? distanceToBoxM(meta.bounds_wgs84, lon, lat) : 0;
        if (code === null && awayM === 0) grid21NullZeroAway++;
      }
    }

    // 2. 41x41 grid inside meta.bounds_wgs84 -> 28 points with code===null, awayM===0, nearby.length > 0
    let grid41DroppedNearby = 0;
    const grid41Total = 41 * 41;
    for (let ix = 0; ix < 41; ix++) {
      const lon = x0 + (ix / 40) * (x1 - x0);
      for (let iy = 0; iy < 41; iy++) {
        const lat = y0 + (iy / 40) * (y1 - y0);
        const code = formationAt(geologyIndex, lon, lat);
        const awayM = code === null ? distanceToBoxM(meta.bounds_wgs84, lon, lat) : 0;
        if (code === null && awayM === 0) {
          const nearby = formationsNearby(geologyIndex, lon, lat, 300, null);
          if (nearby.length > 0) grid41DroppedNearby++;
        }
      }
    }

    // 3. fitBox mobile crash <= 430 px
    const PANEL_WIDTH = 360;
    const pad = 0.01;
    const testBounds = [
      [4.28 - pad, 44.53 - pad],
      [4.31 + pad, 44.55 + pad],
    ];
    const fitBoxResults = {};
    for (const width of [1280, 431, 430, 420, 390, 375]) {
      try {
        const vp = new WebMercatorViewport({ width, height: 844 }).fitBounds(testBounds, {
          padding: { left: PANEL_WIDTH + 30, right: 40, top: 40, bottom: 40 },
        });
        fitBoxResults[width] = { ok: true, zoom: Number(vp.zoom.toFixed(2)) };
      } catch (err) {
        fitBoxResults[width] = { ok: false, error: err instanceof Error ? err.message : String(err) };
      }
    }

    // 4. formationsNearby 13/60 misses on first 60 mineral sites (300 m radius vs 20x72 dense grid)
    let nearbyMissCount = 0;
    const nearbyMissSamples = [];
    for (let idx = 0; idx < 60; idx++) {
      const [lon, lat] = sitesGeo.features[idx].geometry.coordinates;
      const here = formationAt(geologyIndex, lon, lat);
      const fast = new Set(formationsNearby(geologyIndex, lon, lat, 300, here));
      const dense = new Set();
      for (let r = 15; r <= 300; r += 15) {
        for (let b = 0; b < 360; b += 5) {
          const [px, py] = offsetPoint(lon, lat, r, b);
          const c = formationAt(geologyIndex, px, py);
          if (c !== null && c !== here) dense.add(c);
        }
      }
      const missed = [...dense].filter((c) => !fast.has(c));
      if (missed.length > 0) {
        nearbyMissCount++;
        if (nearbyMissSamples.length < 5) {
          nearbyMissSamples.push({ index: idx, lon, lat, fast: [...fast], missed });
        }
      }
    }

    // 5. locate.formationAt parity on 347/347 boreholes and 176/176 sites vs ask_index.json
    let boreholeDiffs = 0;
    for (let i = 0; i < boreholes.length; i++) {
      const got = formationAt(geologyIndex, boreholes[i].lon, boreholes[i].lat);
      const expected = askIndex.host.boreholes[boreholes[i].id] ?? null;
      if (got !== expected) boreholeDiffs++;
    }
    let siteDiffs = 0;
    for (let i = 0; i < sitesGeo.features.length; i++) {
      const [lon, lat] = sitesGeo.features[i].geometry.coordinates;
      const got = formationAt(geologyIndex, lon, lat);
      if (got !== askIndex.host.sites[i]) siteDiffs++;
    }

    // 6. Verify App.tsx exact line numbers at HEAD f5c71d4
    const appLines = readFileSync(path.join(WEB_DIR, 'src/App.tsx'), 'utf8').split('\n');
    const lineChecks = {
      83: { expected: 'const PANEL_WIDTH = 360;', actual: appLines[82]?.trim() },
      375: { expected: 'awayM: code === null && meta ? distanceToBoxM(meta.bounds_wgs84, fix.lon, fix.lat) : 0,', actual: appLines[374]?.trim() },
      421: { expected: "const onGround = !info.layer || !info.object || info.layer.id === 'geology';", actual: appLines[420]?.trim() },
      473: { expected: 'const fitBox = ([minLon, minLat, maxLon, maxLat]: Bbox) => {', actual: appLines[472]?.trim() },
      480: { expected: '{ padding: { left: PANEL_WIDTH + 30, right: 40, top: 40, bottom: 40 } },', actual: appLines[479]?.trim() },
      537: { expected: 'if (framed.current || !here || here.awayM > 0) return;', actual: appLines[536]?.trim() },
      662: { expected_substr: 'favMeta.test.sites_on_trias', actual: appLines[661]?.trim() },
      747: { expected: '} else if (here.code === null) {', actual: appLines[746]?.trim() },
      850: { expected: "return d < 0.1 ? 'less than 0.1 km' : `about ${d.toFixed(1)} km`;", actual: appLines[849]?.trim() },
    };

    assert.equal(grid21NullZeroAway, 220);
    assert.equal(grid41DroppedNearby, 28);
    assert.equal(fitBoxResults[1280].ok, true);
    for (const w of [430, 420, 390, 375]) {
      assert.equal(fitBoxResults[w].ok, false);
    }
    assert.equal(nearbyMissCount, 13);
    assert.equal(boreholeDiffs, 0);
    assert.equal(siteDiffs, 0);
    for (const [ln, check] of Object.entries(lineChecks)) {
      if (check.expected) assert.equal(check.actual, check.expected, `App.tsx line ${ln}`);
      if (check.expected_substr) assert.ok(check.actual?.includes(check.expected_substr), `App.tsx line ${ln}`);
    }

    const report = {
      bbox_grid21_null_zero_away: { count: grid21NullZeroAway, total: grid21Total },
      bbox_grid41_dropped_nearby: { count: grid41DroppedNearby, total: grid41Total },
      fitBox_viewport_widths: fitBoxResults,
      formationsNearby_300m_misses: { missed_sites: nearbyMissCount, tested_sites: 60, samples: nearbyMissSamples },
      formationAt_parity: {
        boreholes_total: boreholes.length,
        boreholes_diffs: boreholeDiffs,
        sites_total: sitesGeo.features.length,
        sites_diffs: siteDiffs,
      },
      app_tsx_head_lines: lineChecks,
    };

    writeFileSync(OUT_JSON, JSON.stringify(report, null, 2) + '\n', 'utf8');
    console.log('=== WAVE 2 LOCATE & WEB VERIFICATION ===');
    console.log(`Out-of-Ardeche inside bbox (21x21): ${grid21NullZeroAway}/${grid21Total}`);
    console.log(`Dropped nearby border pts (41x41):  ${grid41DroppedNearby}/${grid41Total}`);
    console.log(`fitBox width=1280: ${JSON.stringify(fitBoxResults[1280])}; width<=430: ${JSON.stringify(fitBoxResults[430])}`);
    console.log(`formationsNearby 300m misses:       ${nearbyMissCount}/60`);
    console.log(`formationAt parity:                 boreholes ${boreholes.length - boreholeDiffs}/${boreholes.length}, sites ${sitesGeo.features.length - siteDiffs}/${sitesGeo.features.length}`);
    console.log(`App.tsx HEAD line checks:           all ${Object.keys(lineChecks).length} verified`);
    console.log(`Wrote ${OUT_JSON}`);
  } finally {
    await vite.close();
    rmSync(viteCacheDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
