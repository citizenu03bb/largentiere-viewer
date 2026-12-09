#!/usr/bin/env node
/**
 * Python-vs-TypeScript parity & web edge-case verification for largentiere-viewer.
 *
 * Run strictly read-only from anywhere (uses Vite SSR loader with temp cacheDir):
 *   node docs/review/redteam_web_parity.mjs   (from the repository root)
 *
 * Outputs:
 *   docs/review/artifacts/m3_web_parity.json
 *   (stdout captured to docs/review/artifacts/m3_web_parity.log)
 */

import { mkdirSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { inflateSync } from 'node:zlib';

const __filename = fileURLToPath(import.meta.url);
const __dirname = path.dirname(__filename);
const ROOT = path.resolve(__dirname, '../..');
const WEB_DIR = path.join(ROOT, 'web');
const DATA_DIR = path.join(WEB_DIR, 'public/data');
const ARTIFACTS_DIR = path.join(ROOT, 'docs/review/artifacts');
const OUT_JSON = path.join(ARTIFACTS_DIR, 'm3_web_parity.json');

// ---- Minimal strict 8-bit RGBA PNG decoder (validates IHDR, unfilters 0..4) ----
function decodePngRgba(filePath) {
  const buf = readFileSync(filePath);
  const sig = '89504e470d0a1a0a';
  if (buf.subarray(0, 8).toString('hex') !== sig) throw new Error(`Not a PNG: ${filePath}`);
  let pos = 8;
  let width = 0;
  let height = 0;
  let bitDepth = 0;
  let colorType = 0;
  const idatChunks = [];
  while (pos < buf.length) {
    const len = buf.readUInt32BE(pos);
    const type = buf.subarray(pos + 4, pos + 8).toString('ascii');
    const data = buf.subarray(pos + 8, pos + 8 + len);
    pos += 12 + len;
    if (type === 'IHDR') {
      width = data.readUInt32BE(0);
      height = data.readUInt32BE(4);
      bitDepth = data[8];
      colorType = data[9];
      if (bitDepth !== 8 || colorType !== 6 || data[10] !== 0 || data[11] !== 0 || data[12] !== 0) {
        throw new Error(`Unsupported PNG format in ${filePath}: bitDepth=${bitDepth}, colorType=${colorType}`);
      }
    } else if (type === 'IDAT') {
      idatChunks.push(data);
    } else if (type === 'IEND') {
      break;
    }
  }
  const raw = inflateSync(Buffer.concat(idatChunks));
  const bpp = 4;
  const stride = width * bpp;
  const pixels = new Uint8ClampedArray(height * stride);
  const paeth = (a, b, c) => {
    const p = a + b - c;
    const pa = Math.abs(p - a);
    const pb = Math.abs(p - b);
    const pc = Math.abs(p - c);
    return pa <= pb && pa <= pc ? a : pb <= pc ? b : c;
  };
  for (let y = 0; y < height; y++) {
    const rowStart = y * (stride + 1);
    const filter = raw[rowStart];
    const outRow = y * stride;
    const prevRow = (y - 1) * stride;
    for (let x = 0; x < stride; x++) {
      const val = raw[rowStart + 1 + x];
      const a = x >= bpp ? pixels[outRow + x - bpp] : 0;
      const b = y > 0 ? pixels[prevRow + x] : 0;
      const c = y > 0 && x >= bpp ? pixels[prevRow + x - bpp] : 0;
      let recon = val;
      if (filter === 1) recon = (val + a) & 0xff;
      else if (filter === 2) recon = (val + b) & 0xff;
      else if (filter === 3) recon = (val + ((a + b) >> 1)) & 0xff;
      else if (filter === 4) recon = (val + paeth(a, b, c)) & 0xff;
      else if (filter !== 0) throw new Error(`Unknown PNG filter ${filter}`);
      pixels[outRow + x] = recon;
    }
  }
  return { width, height, pixels };
}

const mercatorY = (lat) => {
  const r = (lat * Math.PI) / 180;
  return Math.log(Math.tan(Math.PI / 4 + r / 2));
};
const invMercatorY = (y) => ((2 * Math.atan(Math.exp(y)) - Math.PI / 2) * 180) / Math.PI;

async function main() {
  mkdirSync(ARTIFACTS_DIR, { recursive: true });
  const viteCacheDir = path.join(tmpdir(), `vite-redteam-${process.pid}`);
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
    const favMod = await vite.ssrLoadModule('/src/favourability.ts');
    const pyMod = await vite.ssrLoadModule('/src/ask/py.ts');
    const engMod = await vite.ssrLoadModule('/src/ask/engine.ts');
    const searchMod = await vite.ssrLoadModule('/src/ask/legendSearch.ts');
    const dataMod = await vite.ssrLoadModule('/src/ask/data.ts');

    const report = {
      timestamp_utc: new Date().toISOString(),
    };

    // -------------------------------------------------------------------------
    // 1. Pixel-by-pixel evidence.png (cellAt) vs favourability.png class parity
    // -------------------------------------------------------------------------
    console.log('\n=== 1. FAVOURABILITY RASTER & CELLAT PARITY ===');
    const favMeta = JSON.parse(readFileSync(path.join(DATA_DIR, 'favourability.json'), 'utf8'));
    const evImg = decodePngRgba(path.join(DATA_DIR, 'evidence.png'));
    const favImg = decodePngRgba(path.join(DATA_DIR, 'favourability.png'));
    const [west, south, east, north] = favMeta.bounds;
    const yNorth = mercatorY(north);
    const ySouth = mercatorY(south);

    let onMapPixels = 0;
    let mismatches = 0;
    let cellAtChecked = 0;
    let cellAtCoordDrift = 0;
    let negativeTopSharePixels = 0;
    const transitions = {};
    const sampleMismatches = [];

    const classLabelFromRgb = (r, g, b, a) => {
      if (a === 0) return 'unshaded';
      for (const c of favMeta.classes) {
        if (c.color[0] === r && c.color[1] === g && c.color[2] === b) return c.label;
      }
      return 'unknown';
    };

    for (let py = 0; py < evImg.height; py++) {
      const vCenter = (py + 0.5) / evImg.height;
      const lat = invMercatorY(yNorth - vCenter * (yNorth - ySouth));
      for (let px = 0; px < evImg.width; px++) {
        const idx = (py * evImg.width + px) * 4;
        const r = evImg.pixels[idx];
        const fr = favImg.pixels[idx];
        const fg = favImg.pixels[idx + 1];
        const fb = favImg.pixels[idx + 2];
        const fa = favImg.pixels[idx + 3];
        if (r === 0 && fa === 0) continue;
        if (r !== 0) onMapPixels++;

        const uCenter = (px + 0.5) / evImg.width;
        const lon = west + uCenter * (east - west);
        const cell = favMod.cellAt(favMeta, evImg, lon, lat);
        cellAtChecked++;
        if (cell && cell.top < 0) negativeTopSharePixels++;
        const cellClass = cell ? cell.className ?? 'unshaded' : 'off_map';
        const pngClass = classLabelFromRgb(fr, fg, fb, fa);

        // Verify pixel center mapped back to exact same (px, py)
        const uBack = Math.floor(((lon - west) / (east - west)) * evImg.width);
        const vBack = Math.floor(((yNorth - mercatorY(lat)) / (yNorth - ySouth)) * evImg.height);
        if (uBack !== px || vBack !== py) cellAtCoordDrift++;

        if (cellClass !== pngClass) {
          mismatches++;
          const key = `favourability.png=${pngClass} -> cellAt=${cellClass}`;
          transitions[key] = (transitions[key] ?? 0) + 1;
          if (sampleMismatches.length < 10) {
            sampleMismatches.push({ px, py, lon: Number(lon.toFixed(6)), lat: Number(lat.toFixed(6)), cellScore: cell?.score ?? null, pngClass, cellClass });
          }
        }
      }
    }

    // Boundary checks for cellAt
    const boundaryChecks = {
      corner_west_north: favMod.cellAt(favMeta, evImg, west, north),
      corner_east_south: favMod.cellAt(favMeta, evImg, east, south),
      just_inside_east_south: favMod.cellAt(favMeta, evImg, east - 1e-9, south + 1e-9),
      lat_neg_90: favMod.cellAt(favMeta, evImg, 4.29, -90),
      lat_pos_90: favMod.cellAt(favMeta, evImg, 4.29, 90),
      topShare_max_quantized_1_0: favMod.topShare(1.0, favMeta.score_quantiles),
      score_quantiles_last: favMeta.score_quantiles[favMeta.score_quantiles.length - 1],
    };

    report.raster_parity = {
      dimensions: [evImg.width, evImg.height],
      total_pixels: evImg.width * evImg.height,
      on_map_pixels: onMapPixels,
      cellAt_checked: cellAtChecked,
      coord_inverse_drift_pixels: cellAtCoordDrift,
      negative_top_share_pixels: negativeTopSharePixels,
      mismatched_class_pixels: mismatches,
      mismatch_pct_of_on_map: Number(((100 * mismatches) / onMapPixels).toFixed(4)),
      transitions,
      sample_mismatches: sampleMismatches,
      boundary_checks: boundaryChecks,
    };
    console.log(`[1] Checked ${cellAtChecked} pixels (${onMapPixels} on-map); coord inverse drift=${cellAtCoordDrift}; negative topShare pixels=${negativeTopSharePixels}`);
    console.log(`[1] Class mismatches (favourability.png vs TS cellAt(evidence.png)): ${mismatches} (${report.raster_parity.mismatch_pct_of_on_map}%)`);
    console.log('[1] Transitions:', transitions);
    console.log(`[1] cellAt(4.29, -90) in TS=${boundaryChecks.lat_neg_90} (vs Python ValueError crash)`);

    // -------------------------------------------------------------------------
    // 2. App.tsx:682-686 (toFixed(1)) vs engine.ts:235 (pyFixed) parity
    // -------------------------------------------------------------------------
    console.log('\n=== 2. DISTANCE ROUNDING PARITY (App.tsx toFixed vs engine.ts pyFixed) ===');
    const appKm = (reach, membership) => {
      if (membership <= 0) return `more than ${reach / 1000} km`;
      const d = ((1 - membership) * reach) / 1000;
      return d < 0.1 ? 'less than 0.1 km' : `about ${d.toFixed(1)} km`;
    };

    const midpointKmCases = [0.05, 0.15, 0.25, 0.35, 0.45, 0.55, 0.65, 0.75, 0.85, 0.95, 1.05, 1.25, 1.45, 2.05, 2.25, 2.45];
    const midpointDiffs = [];
    for (const kmVal of midpointKmCases) {
      const m = 1 - (kmVal * 1000) / 3000;
      const appStr = appKm(3000, m);
      const engStr = engMod.distancePhrase(3000, m);
      if (appStr !== engStr) {
        midpointDiffs.push({ target_km: kmVal, membership: m, raw_d: ((1 - m) * 3000) / 1000, app_tsx: appStr, engine_ts: engStr });
      }
    }

    // Check all 256 uint8 steps for contact_reach_m=3000 and fault_reach_m=1000
    const uint8Diffs = [];
    for (const reach of [favMeta.contact_reach_m, favMeta.fault_reach_m]) {
      for (let byte = 0; byte <= 255; byte++) {
        const mem = byte / 255;
        const appStr = appKm(reach, mem);
        const engStr = engMod.distancePhrase(reach, mem);
        if (appStr !== engStr) {
          uint8Diffs.push({ reach_m: reach, byte, membership: mem, km: ((1 - mem) * reach) / 1000, app_tsx: appStr, engine_ts: engStr });
        }
      }
    }

    // Also direct pyFixed vs toFixed on exact binary-representable halves like 0.25 -> 1 digit (exact binary 0.25) and 0.5 -> 0 digits
    const exactBinaryHalves = [0.25, 0.75, 1.25, 1.75, 2.25, 2.75].map((x) => ({
      x,
      toFixed_1: x.toFixed(1),
      pyFixed_1: pyMod.pyFixed(x, 1),
      differs: x.toFixed(1) !== pyMod.pyFixed(x, 1),
    }));

    report.distance_rounding_parity = {
      midpoint_km_tested: midpointKmCases.length,
      midpoint_diffs: midpointDiffs,
      uint8_channel_diffs_across_256_steps: uint8Diffs,
      exact_binary_quarter_halves: exactBinaryHalves,
    };
    console.log(`[2] Midpoint km diffs (3000m reach): ${midpointDiffs.length}/${midpointKmCases.length}`);
    console.log(`[2] Uint8 channel diffs (3000m & 1000m): ${uint8Diffs.length}/512`, uint8Diffs);
    console.log(`[2] Exact binary .25/.75 toFixed(1) vs pyFixed(1) diffs: ${exactBinaryHalves.filter((x) => x.differs).length}/${exactBinaryHalves.length}`);

    // -------------------------------------------------------------------------
    // 3. formation_at (Shapely within/contains vs browserAsk.ts ray-casting inRing)
    // -------------------------------------------------------------------------
    console.log('\n=== 3. POINT-IN-POLYGON (browserAsk.ts inRing vs ask_index.json / Shapely) ===');
    const geologyFc = JSON.parse(readFileSync(path.join(DATA_DIR, 'geology.geojson'), 'utf8'));
    const askIndex = JSON.parse(readFileSync(path.join(DATA_DIR, 'ask_index.json'), 'utf8'));
    const boreholes = JSON.parse(readFileSync(path.join(DATA_DIR, 'boreholes.json'), 'utf8'));
    const sitesFc = JSON.parse(readFileSync(path.join(DATA_DIR, 'mineral_sites.geojson'), 'utf8'));

    // Exact copy of browserAsk.ts:45-76
    const shapes = geologyFc.features.map((f) => {
      const polygons = f.geometry.type === 'Polygon' ? [f.geometry.coordinates] : f.geometry.coordinates;
      const xs = polygons.flatMap((p) => p[0].map((c) => c[0]));
      const ys = polygons.flatMap((p) => p[0].map((c) => c[1]));
      return { code: f.properties.legend_code, bbox: [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)], polygons };
    });
    const inRing = (ring, x, y) => {
      let inside = false;
      for (let i = 0, j = ring.length - 1; i < ring.length; j = i++) {
        const [xi, yi] = ring[i];
        const [xj, yj] = ring[j];
        if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) inside = !inside;
      }
      return inside;
    };
    const formationAtJS = (lon, lat) => {
      for (const s of shapes) {
        const [x0, y0, x1, y1] = s.bbox;
        if (lon < x0 || lon > x1 || lat < y0 || lat > y1) continue;
        if (s.polygons.some((p) => inRing(p[0], lon, lat) && !p.slice(1).some((h) => inRing(h, lon, lat)))) return s.code;
      }
      return null;
    };

    // 3a. Compare against ask_index.json host formations (Shapely within) on all boreholes & sites
    const holeMismatches = [];
    for (const h of boreholes) {
      const pyCode = askIndex.host.boreholes[h.id] ?? null;
      const jsCode = formationAtJS(h.lon, h.lat);
      if (pyCode !== jsCode) holeMismatches.push({ id: h.id, lon: h.lon, lat: h.lat, shapely: pyCode, js_inRing: jsCode });
    }
    const siteMismatches = [];
    sitesFc.features.forEach((f, idx) => {
      const [lon, lat] = f.geometry.coordinates;
      const pyCode = askIndex.host.sites[idx] ?? null;
      const jsCode = formationAtJS(lon, lat);
      if (pyCode !== jsCode) siteMismatches.push({ index: idx, lon, lat, shapely: pyCode, js_inRing: jsCode });
    });

    // 3b. Boundary vertex & edge midpoint probing on first 100 polygons (Shapely .contains() is ALWAYS False on boundary!)
    let verticesTested = 0;
    let verticesInsideJS = 0;
    let midpointsTested = 0;
    let midpointsInsideJS = 0;
    let polygonsWithHoles = 0;
    let holeInteriorPointsTested = 0;
    let holeInteriorCorrectlyExcluded = 0;
    for (const s of shapes) {
      const poly = s.polygons[0];
      if (poly.length > 1) polygonsWithHoles++;
    }
    for (const s of shapes.slice(0, 100)) {
      const ring = s.polygons[0][0];
      if (ring.length >= 3) {
        const v0 = ring[0];
        verticesTested++;
        if (inRing(ring, v0[0], v0[1])) verticesInsideJS++;
        const midX = (ring[0][0] + ring[1][0]) / 2;
        const midY = (ring[0][1] + ring[1][1]) / 2;
        midpointsTested++;
        if (inRing(ring, midX, midY)) midpointsInsideJS++;
      }
      if (s.polygons[0].length > 1) {
        const hole = s.polygons[0][1];
        const cx = hole.slice(0, -1).reduce((a, p) => a + p[0], 0) / (hole.length - 1);
        const cy = hole.slice(0, -1).reduce((a, p) => a + p[1], 0) / (hole.length - 1);
        holeInteriorPointsTested++;
        if (!s.polygons.some((p) => inRing(p[0], cx, cy) && !p.slice(1).some((h) => inRing(h, cx, cy)))) {
          holeInteriorCorrectlyExcluded++;
        }
      }
    }

    report.polygon_parity = {
      geology_feature_count: shapes.length,
      polygons_with_holes: polygonsWithHoles,
      boreholes_tested: boreholes.length,
      boreholes_shapely_vs_inRing_mismatches: holeMismatches,
      sites_tested: sitesFc.features.length,
      sites_shapely_vs_inRing_mismatches: siteMismatches,
      boundary_semantics_divergence: {
        note: 'Shapely .contains(point) is always false on polygon boundary (vertices/edges); JS inRing ray-casting is asymmetric (sometimes true, sometimes false).',
        vertices_tested: verticesTested,
        vertices_returning_true_in_JS_inRing: verticesInsideJS,
        edge_midpoints_tested: midpointsTested,
        edge_midpoints_returning_true_in_JS_inRing: midpointsInsideJS,
        hole_centroids_tested_in_first_100: holeInteriorPointsTested,
        hole_centroids_excluded: holeInteriorCorrectlyExcluded,
      },
    };
    console.log(`[3] Boreholes (${boreholes.length}) Shapely vs JS inRing mismatches: ${holeMismatches.length}`);
    console.log(`[3] Sites (${sitesFc.features.length}) Shapely vs JS inRing mismatches: ${siteMismatches.length}`);
    console.log(`[3] Boundary vertices returning true in JS inRing (Shapely always false): ${verticesInsideJS}/${verticesTested}; edge midpoints: ${midpointsInsideJS}/${midpointsTested}`);

    // -------------------------------------------------------------------------
    // 4. App.tsx:354 3D ground-click predicate evaluation
    // -------------------------------------------------------------------------
    console.log('\n=== 4. APP.TSX 3D GROUND-CLICK PREDICATE CHECK ===');
    const appSource = readFileSync(path.join(WEB_DIR, 'src/App.tsx'), 'utf8');
    const appLines = appSource.split('\n');
    const onGroundIdx = appLines.findIndex((l) => l.includes('const onGround ='));
    const onGroundLineNum = onGroundIdx >= 0 ? onGroundIdx + 1 : null;
    const onGroundLine = onGroundIdx >= 0 ? appLines[onGroundIdx].trim() : '';
    const onGroundMatch = onGroundLine === "const onGround = !info.layer || !info.object || info.layer.id === 'geology';";
    const evalOnGround = (info) => !info.layer || !info.object || info.layer.id === 'geology';
    const clickScenarios = [
      { scenario: '2d_empty_basemap', info: { layer: null, object: null, coordinate: [4.29, 44.54] }, expected_cell_pick: true },
      { scenario: '2d_geology_polygon', info: { layer: { id: 'geology' }, object: { properties: { legend_code: 211 } }, coordinate: [4.29, 44.54] }, expected_cell_pick: true },
      { scenario: '3d_geology_visible_click', info: { layer: { id: 'geology' }, object: { properties: { legend_code: 211 } }, coordinate: [4.29, 44.54] }, expected_cell_pick: true },
      { scenario: '3d_geology_hidden_terrain_click', info: { layer: { id: 'terrain' }, object: { bbox: {} }, coordinate: [4.29, 44.54] }, expected_cell_pick: true },
      { scenario: '3d_mineral_site_click', info: { layer: { id: 'sites' }, object: { properties: { kind: 'stratiform' } }, coordinate: [4.29, 44.54] }, expected_cell_pick: false },
      { scenario: '3d_borehole_collar_click', info: { layer: { id: 'boreholes-collars' }, object: { id: 'BSS1' }, coordinate: [4.29, 44.54] }, expected_cell_pick: false },
    ].map((s) => {
      const actual = evalOnGround(s.info);
      return { ...s, actual_onGround: actual, bug_reproduced: actual !== s.expected_cell_pick };
    });

    report.app_3d_ground_click = {
      onGround_line_number: onGroundLineNum,
      onGround_line_text: onGroundLine,
      exact_predicate_verified: onGroundMatch,
      scenarios: clickScenarios,
    };
    console.log(`[4] App.tsx:${onGroundLineNum} exact match: ${onGroundMatch} -> ${onGroundLine}`);
    for (const s of clickScenarios) {
      if (s.bug_reproduced) console.log(`[4] BUG REPRODUCED (${s.scenario}): expected=${s.expected_cell_pick}, actual=${s.actual_onGround}`);
    }

    // -------------------------------------------------------------------------
    // 5. legendSearch.ts BM25 parity gaps vs embeddinggemma fixtures
    // -------------------------------------------------------------------------
    console.log('\n=== 5. LEGENDSEARCH.TS BM25 PARITY GAPS ===');
    const legendRows = JSON.parse(readFileSync(path.join(DATA_DIR, 'legend.json'), 'utf8'));
    const legendMap = new Map(legendRows.map((e) => [e.legend_code, e]));
    const bm25 = searchMod.legendSearch(legendMap);
    const fixtures = JSON.parse(readFileSync(path.join(WEB_DIR, 'src/ask/fixtures.json'), 'utf8'));

    let totalOverlap = 0;
    let firstHits = 0;
    const perQuery = [];
    for (const [query, embedded] of fixtures.legend_searches) {
      const found = bm25(query, 4);
      const shared = found.filter((c) => embedded.includes(c)).length;
      totalOverlap += shared;
      if (found.includes(embedded[0])) firstHits++;
      perQuery.push({ query, shared, bm25: found, embedding: embedded });
    }
    const extraQueries = ['Muschelkalk', 'Keuper', 'Buntsandstein', 'galena', 'sphalerite', 'Where is the sandstone in the district?', 'granite', 'dolomite'].map((q) => ({
      query: q,
      bm25_top4: bm25(q, 4).map((c) => ({ code: c, notation: legendMap.get(c)?.notation, desc: legendMap.get(c)?.description.slice(0, 70) })),
    }));

    report.legend_search_parity = {
      queries_count: fixtures.legend_searches.length,
      total_overlap: totalOverlap,
      total_slots: fixtures.legend_searches.length * 4,
      overlap_pct: Number(((100 * totalOverlap) / (fixtures.legend_searches.length * 4)).toFixed(2)),
      embedding_top1_in_bm25_top4: firstHits,
      zero_overlap_queries: perQuery.filter((p) => p.shared === 0).map((p) => p.query),
      targeted_probes: extraQueries,
    };
    console.log(`[5] BM25 vs embeddinggemma: ${totalOverlap}/${fixtures.legend_searches.length * 4} (${report.legend_search_parity.overlap_pct}%), top1 in top4: ${firstHits}/${fixtures.legend_searches.length}`);
    for (const eq of extraQueries) {
      console.log(`[5] BM25(${JSON.stringify(eq.query)}): ${eq.bm25_top4.length} hits -> ${eq.bm25_top4.map((h) => h.code).join(',')}`);
    }

    // -------------------------------------------------------------------------
    // 6. TS engine parity on red-team edge cases & static checks
    // -------------------------------------------------------------------------
    console.log('\n=== 6. TS ENGINE EDGE CASES & STATIC AUDIT ===');
    const galenaPlan = engMod.finalPlan(JSON.stringify({ about_map: true, area: 'district', legend_query: null, boreholes: { include: true, purposes: [], substances: ['Pb'], min_depth: null, max_depth: null }, sites: { include: true, kinds: [], substances: ['Pb'] }, favourability: false }), 'Where is galena?');
    const asymPlan = engMod.finalPlan(JSON.stringify({ about_map: true, area: 'ardeche', legend_query: null, boreholes: { include: false, purposes: [], substances: [], min_depth: null, max_depth: null }, sites: { include: true, kinds: [], substances: [] }, favourability: false }), 'Old mines near Largentière, Ardèche');
    const depth500_5_5 = engMod.applyDepthPhrases({ about_map: true, area: 'district', legend_query: null, boreholes: { include: false }, sites: { include: false }, favourability: false }, 'Boreholes deeper than 500.5.5 m');
    const [vcCleaned, vcCited] = engMod.validateCitations('See [F-99 (grès)] and F-1 and [F-1].', new Set([1]), new Set(), new Set());

    // Verify wasted search & non-top-4 cell omission in TS gather()
    let tsSearchCalls = 0;
    const askData = dataMod.buildAskData(legendRows, boreholes, sitesFc.features, askIndex, favMeta, (q, k) => {
      tsSearchCalls++;
      return bm25(q, k);
    });
    const favOnlyPlan = engMod.finalPlan(JSON.stringify({ about_map: true, area: 'district', legend_query: null, boreholes: { include: false, purposes: [], substances: [], min_depth: null, max_depth: null }, sites: { include: false, kinds: [], substances: [] }, favourability: true }), 'Why does this cell rank high?');
    const pickedNonTop4 = { lon: 4.2939, lat: 44.542, trias: false, contact: 0.5, faults: 0.5, score: 0.25, top: 0.2, formation: 1 };
    const tsEv = engMod.gather(askData, 'Why does this cell rank high?', favOnlyPlan, pickedNonTop4);

    // Static checks on model.worker.ts, opfs.ts, Ask.tsx, browserAsk.ts
    const workerSrc = readFileSync(path.join(WEB_DIR, 'src/ask/model.worker.ts'), 'utf8');
    const opfsSrc = readFileSync(path.join(WEB_DIR, 'src/ask/opfs.ts'), 'utf8');
    const askSrc = readFileSync(path.join(WEB_DIR, 'src/Ask.tsx'), 'utf8');
    const browserAskSrc = readFileSync(path.join(WEB_DIR, 'src/ask/browserAsk.ts'), 'utf8');

    const staticFindings = {
      model_worker_hardcoded_offsets_lines_21_24: /inputs_embeds:\s*\{\s*dim:\s*1536,\s*q:\s*0,\s*s:\s*201326592,\s*z:\s*251658240/.test(workerSrc),
      model_worker_fixed_q4_dtype_line_102: /dtype:\s*'q4'/.test(workerSrc),
      opfs_unpinned_resolve_main_line_8: /huggingface\.co\/\$\{MODEL_ID\}\/resolve\/main\//.test(opfsSrc),
      opfs_chromium_only_move_line_51: /\.move\(opfsName\(req\)\)/.test(opfsSrc),
      ask_tsx_hardcoded_browser_favourability_line_256: /const favourability = backend\.kind === 'server' \? backend\.favourability : true;/.test(askSrc),
      ask_tsx_no_textarea_maxlength: !/maxLength/.test(askSrc),
      ask_tsx_borehole_chip_returns_null_on_missing_vs_site_fallback: /if \(!hole\) return null;/.test(askSrc) && /site \$\{ref\}/.test(askSrc),
      browser_ask_eager_geology_fetch_before_plan_line_95: /formationAt\(selected\.lon,\s*selected\.lat\)/.test(browserAskSrc),
    };

    report.ts_engine_and_static = {
      galena_wiped_substances: galenaPlan.sites.substances,
      area_asymmetry_ardeche_kept: asymPlan.area,
      depth_500_5_5_divergence_from_py_crash: depth500_5_5.boreholes,
      validate_citations_annotation_bypass: { cleaned: vcCleaned, cited: vcCited },
      gather_wasted_search_calls: tsSearchCalls,
      gather_non_top4_cell_f1_in_formations: tsEv.formations.includes(1),
      gather_non_top4_cell_f1_legend_line_in_evidence: tsEv.text.includes('[F-1] '),
      static_checks: staticFindings,
    };
    console.log('[6] TS galena substances:', galenaPlan.sites.substances);
    console.log('[6] TS wasted search calls:', tsSearchCalls, '| F-1 legend line in evidence:', tsEv.text.includes('[F-1] '));
    console.log('[6] Static findings:', staticFindings);

    // Also inspect App.tsx PANEL_WIDTH vs styles.css
    const cssSrc = readFileSync(path.join(WEB_DIR, 'src/styles.css'), 'utf8');
    const panelWidthApp = appSource.match(/const PANEL_WIDTH = (\d+);/)?.[1];
    const panelCssBlock = cssSrc.match(/\.panel\s*\{[^}]*\}/)?.[0] ?? '';
    report.ui_layout_parity = {
      app_tsx_panel_width: panelWidthApp ? Number(panelWidthApp) : null,
      css_panel_block: panelCssBlock,
    };

    const fsPromises = await import('node:fs/promises');
    await fsPromises.writeFile(OUT_JSON, JSON.stringify(report, null, 2) + '\n');
    console.log(`\nWrote ${OUT_JSON}`);
  } finally {
    await vite.close();
    rmSync(viteCacheDir, { recursive: true, force: true });
  }
}

main().catch((err) => {
  console.error(err);
  process.exit(1);
});
