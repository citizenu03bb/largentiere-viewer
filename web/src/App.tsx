import { useEffect, useMemo, useRef, useState } from 'react';
import DeckGL from '@deck.gl/react';
import { FlyToInterpolator, WebMercatorViewport, type Layer, type MapViewState, type PickingInfo } from '@deck.gl/core';
import { BitmapLayer, GeoJsonLayer, PathLayer, ScatterplotLayer } from '@deck.gl/layers';
import { TerrainLayer } from '@deck.gl/geo-layers';
import { PathStyleExtension, _TerrainExtension as TerrainExtension, type PathStyleExtensionProps } from '@deck.gl/extensions';
import { Map as BaseMap } from 'react-map-gl/maplibre';
import type { StyleSpecification } from 'maplibre-gl';
// Bundle the terrain mesh worker instead of letting loaders.gl fetch it from a CDN.
import terrainWorkerUrl from '@loaders.gl/terrain/terrain-worker.js?url';
import {
  BOREHOLE_STYLE,
  DATA_URL,
  SITE_STYLE,
  hexToRgba,
  type Borehole,
  type FaultFeature,
  type GeologyFeature,
  type LegendEntry,
  type Metadata,
  type SiteFeature,
  type VeinFeature,
} from './data';
import Ask, { type AskResult, type AskTarget } from './Ask';
import { FAVOURABILITY_URL, cellAt, loadEvidence, type Cell, type Evidence, type FavourabilityMeta } from './favourability';
import { ASK_INDEX_URL, type AskIndex } from './ask/data';
import { distanceToBoxM, formationAt, formationsNearby, indexGeology, type GeologyIndex } from './locate';
import { useGeolocation, type Fix } from './useGeolocation';

const LARGENTIERE: MapViewState = { longitude: 4.2939, latitude: 44.542, zoom: 12, pitch: 0, bearing: 0 };
const ARDECHE: MapViewState = { longitude: 4.37, latitude: 44.8, zoom: 8.6, pitch: 0, bearing: 0 };
const PITCH_3D = 60;
const BEARING_3D = -25;
const LABEL_MIN_ZOOM = 11;

// IGN Géoplateforme open WMTS: Plan IGN v2 plus hillshade, no API key.
const ign = (layer: string, style = 'normal') =>
  `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=${layer}&STYLE=${style}&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`;
const PLAN_IGN = ign('GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2');
// IGN serves France only from zoom 13 (404 over the sea, Spain or Italy): request basemap tiles
// only around Ardèche (the department plus about 60 km, all in France).
const BASEMAP_BOUNDS: [number, number, number, number] = [3.1, 43.6, 5.65, 46.1];
const BASEMAP: StyleSpecification = {
  version: 8,
  sources: {
    plan: { type: 'raster', tiles: [PLAN_IGN], tileSize: 256, maxzoom: 19, bounds: BASEMAP_BOUNDS, attribution: '© IGN' },
    relief: {
      type: 'raster',
      tiles: [ign('ELEVATION.ELEVATIONGRIDCOVERAGE.SHADOW', 'estompage_grayscale')],
      tileSize: 256,
      maxzoom: 15,
      bounds: BASEMAP_BOUNDS,
    },
  },
  layers: [
    { id: 'plan', type: 'raster', source: 'plan', paint: { 'raster-saturation': -0.6 } },
    { id: 'relief', type: 'raster', source: 'relief', paint: { 'raster-opacity': 0.35 } },
  ],
};

// Open terrain tiles (Terrarium encoding, AWS Open Data), about 30 m resolution in France.
const TERRARIUM = 'https://s3.amazonaws.com/elevation-tiles-prod/terrarium/{z}/{x}/{y}.png';
const terrariumDecoder = (exaggeration: number) => ({
  rScaler: 256 * exaggeration,
  gScaler: exaggeration,
  bScaler: exaggeration / 256,
  offset: -32768 * exaggeration,
});

const dashes = new PathStyleExtension({ dash: true });
const onTerrain = new TerrainExtension();

type Mode = '2d' | '3d';

// `?view=3d` opens the 3D view directly, for links and screenshots.
const INITIAL_MODE: Mode = new URLSearchParams(window.location.search).get('view') === '3d' ? '3d' : '2d';
const DIMMED = 45;
const RING: [number, number, number, number] = [255, 214, 0, 255];
const YOU: [number, number, number, number] = [26, 115, 232, 255];
// Beyond this, a fix comes from Wi-Fi or the network rather than GPS.
const COARSE_FIX_M = 500;
const NEARBY_MAX_M = 300;
const PANEL_WIDTH = 360;
const dim = (c: readonly number[], on: boolean): [number, number, number, number] => [c[0], c[1], c[2], on ? (c[3] ?? 255) : DIMMED];
type Bbox = [number, number, number, number];

/** Bounding box of each formation's polygons, by legend code. */
function boundsByFormation(features: GeologyFeature[]): Map<number, Bbox> {
  const out = new Map<number, Bbox>();
  const visit = (coords: unknown, b: Bbox): void => {
    if (typeof (coords as number[])[0] === 'number') {
      const [x, y] = coords as number[];
      b[0] = Math.min(b[0], x);
      b[1] = Math.min(b[1], y);
      b[2] = Math.max(b[2], x);
      b[3] = Math.max(b[3], y);
    } else for (const c of coords as unknown[]) visit(c, b);
  };
  for (const f of features) {
    if (f.geometry.type !== 'Polygon' && f.geometry.type !== 'MultiPolygon') continue;
    const code = f.properties.legend_code;
    const b = out.get(code) ?? [Infinity, Infinity, -Infinity, -Infinity];
    visit(f.geometry.coordinates, b);
    out.set(code, b);
  }
  return out;
}
const tilt = (mode: Mode) =>
  mode === '3d' ? { pitch: PITCH_3D, bearing: BEARING_3D, maxPitch: 85 } : { pitch: 0, bearing: 0, maxPitch: 60 };
type Visible = { geology: boolean; favourability: boolean; faults: boolean; veins: boolean; sites: boolean; boreholes: boolean };
type Selection =
  | { type: 'formation'; entry: LegendEntry; sheet?: number }
  | { type: 'site'; site: SiteFeature['properties'] }
  | { type: 'fault'; fault: FaultFeature['properties'] }
  | { type: 'vein'; vein: VeinFeature['properties'] }
  | { type: 'borehole'; hole: Borehole }
  | { type: 'cell'; cell: Cell; lon: number; lat: number };

export default function App() {
  const [viewState, setViewState] = useState<MapViewState>({ ...LARGENTIERE, ...tilt(INITIAL_MODE) });
  const [mode, setMode] = useState<Mode>(INITIAL_MODE);
  const [exaggeration, setExaggeration] = useState(1.5);
  const [surfaceOpacity, setSurfaceOpacity] = useState(0.75);
  const [legend, setLegend] = useState<Map<number, LegendEntry>>(new Map());
  const [meta, setMeta] = useState<Metadata | null>(null);
  const [boreholes, setBoreholes] = useState<Borehole[]>([]);
  const [sites, setSites] = useState<SiteFeature[]>([]);
  const [answer, setAnswer] = useState<AskResult | null>(null);
  // Where each formation is, so a formation chip can frame it: over all of Ardèche (from the
  // geology), and inside the district (ask_index.json, from the pipeline).
  const [formationBounds, setFormationBounds] = useState<Map<number, Bbox>>(new Map());
  const [districtBounds, setDistrictBounds] = useState<Map<number, Bbox>>(new Map());
  const [visible, setVisible] = useState<Visible>({
    geology: true,
    favourability: false,
    faults: true,
    veins: true,
    sites: true,
    boreholes: true,
  });
  const [favMeta, setFavMeta] = useState<FavourabilityMeta | null>(null);
  const [evidence, setEvidence] = useState<Evidence | null>(null);
  const [opacity, setOpacity] = useState(0.7);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [loading, setLoading] = useState(true);
  const [geologyIndex, setGeologyIndex] = useState<GeologyIndex>([]);
  const geo = useGeolocation();
  const fix = geo.state.status === 'on' ? geo.state.fix : null;
  // Frame the position once per locate, not on every update, so the map can still be panned.
  const framed = useRef(false);

  useEffect(() => {
    fetch(DATA_URL.legend)
      .then((r) => r.json() as Promise<LegendEntry[]>)
      .then((rows) => setLegend(new Map(rows.map((row) => [row.legend_code, row]))));
    fetch(DATA_URL.metadata)
      .then((r) => r.json() as Promise<Metadata>)
      .then(setMeta);
    fetch(DATA_URL.boreholes)
      .then((r) => (r.ok ? (r.json() as Promise<Borehole[]>) : []))
      .then(setBoreholes)
      .catch(() => setBoreholes([]));
    fetch(DATA_URL.sites)
      .then((r) => r.json() as Promise<{ features: SiteFeature[] }>)
      .then((fc) => setSites(fc.features));
    fetch(ASK_INDEX_URL)
      .then((r) => (r.ok ? (r.json() as Promise<AskIndex>) : null))
      .then((index) => index && setDistrictBounds(new Map(Object.entries(index.district_bounds).map(([k, v]) => [Number(k), v]))))
      .catch(() => undefined);
    // Optional layer: present only when the pipeline's prospectivity step has run.
    fetch(FAVOURABILITY_URL.meta)
      .then((r) => (r.ok ? (r.json() as Promise<FavourabilityMeta>) : null))
      .then(setFavMeta)
      .catch(() => setFavMeta(null));
  }, []);

  useEffect(() => {
    if (visible.favourability && favMeta && !evidence) loadEvidence(FAVOURABILITY_URL.evidence).then(setEvidence, () => setEvidence(null));
  }, [visible.favourability, favMeta, evidence]);

  // What the last answer points at: the rest of the map is dimmed while it is shown.
  const lit = useMemo(
    () =>
      answer && {
        formations: new Set(answer.formations),
        holes: new Set(answer.boreholes),
        sites: new Set(answer.sites),
      },
    [answer],
  );

  const is3d = mode === '3d';
  const showLabels = viewState.zoom >= LABEL_MIN_ZOOM;

  const layers = useMemo(() => {
    // The terrain extension stays attached in both modes, so switching does not rebuild
    // the 10 000+ geology polygons. Draped layers draw nothing without a terrain layer,
    // so in 2D they use offset mode, which draws them as usual at zero height.
    // In 3D the map layers are draped on the terrain; points float at ground level.
    const drape = { extensions: [onTerrain], terrainDrawMode: is3d ? ('drape' as const) : ('offset' as const) };
    const offset = { extensions: [onTerrain], terrainDrawMode: 'offset' as const };
    const z = (metres: number) => metres * exaggeration;

    const traces = new PathLayer<Borehole>({
      id: 'boreholes-traces',
      data: boreholes,
      visible: is3d && visible.boreholes,
      getPath: (b) => [
        [b.lon, b.lat, z(b.collar_z)],
        [b.lon, b.lat, z(b.collar_z - b.depth)],
      ],
      getColor: (b) => dim(BOREHOLE_STYLE[b.purpose].color, !lit || lit.holes.has(b.id)),
      getWidth: (b) => (lit?.holes.has(b.id) ? 5 : 3),
      widthUnits: 'pixels',
      billboard: true,
      capRounded: true,
      pickable: true,
      autoHighlight: true,
      highlightColor: [255, 230, 0, 255],
      updateTriggers: { getPath: exaggeration, getColor: lit, getWidth: lit },
    });
    const collars = new ScatterplotLayer<Borehole>({
      id: 'boreholes-collars',
      data: boreholes,
      visible: visible.boreholes,
      getPosition: (b) => (is3d ? [b.lon, b.lat, z(b.collar_z)] : [b.lon, b.lat]),
      getFillColor: (b) => dim(BOREHOLE_STYLE[b.purpose].color, !lit || lit.holes.has(b.id)),
      getLineColor: (b) => (lit?.holes.has(b.id) ? RING : dim([255, 255, 255, 255], !lit)),
      stroked: true,
      getLineWidth: (b) => (lit?.holes.has(b.id) ? 3 : 1),
      lineWidthUnits: 'pixels',
      getRadius: (b) => (lit?.holes.has(b.id) ? 7 : is3d ? 3 : 4),
      radiusUnits: 'pixels',
      billboard: true,
      pickable: true,
      autoHighlight: true,
      highlightColor: [255, 230, 0, 255],
      updateTriggers: { getPosition: [is3d, exaggeration], getFillColor: lit, getLineColor: lit, getLineWidth: lit, getRadius: [lit, is3d] },
    });

    const mapLayers: Layer[] = [
      new GeoJsonLayer<GeologyFeature['properties']>({
        id: 'geology',
        data: DATA_URL.geology,
        visible: visible.geology,
        opacity,
        filled: true,
        stroked: true,
        getFillColor: (f) => {
          const color = hexToRgba(legend.get(f.properties.legend_code)?.color ?? null);
          return lit && lit.formations.size > 0 && !lit.formations.has(f.properties.legend_code) ? dim(color, false) : color;
        },
        getLineColor: [60, 60, 60, 90],
        lineWidthMinPixels: 0.4,
        pickable: true,
        autoHighlight: !is3d,
        highlightColor: [255, 255, 255, 90],
        onDataLoad: (fc) => {
          setLoading(false);
          const features = (fc as { features: GeologyFeature[] }).features;
          setFormationBounds(boundsByFormation(features));
          setGeologyIndex(indexGeology(features));
        },
        updateTriggers: { getFillColor: [legend, lit] },
        ...drape,
      }),
      ...(favMeta
        ? [
            new BitmapLayer({
              id: 'favourability',
              image: FAVOURABILITY_URL.image,
              bounds: favMeta.bounds,
              visible: visible.favourability,
              opacity: 0.9,
              textureParameters: { minFilter: 'nearest', magFilter: 'nearest' },
              ...drape,
            }),
          ]
        : []),
      new GeoJsonLayer<FaultFeature['properties'], PathStyleExtensionProps<FaultFeature>>({
        id: 'faults',
        data: DATA_URL.faults,
        visible: visible.faults,
        stroked: true,
        getLineColor: (f) => (f.properties.kind === 'thrust' ? [180, 0, 0, 255] : [20, 20, 20, 230]),
        getLineWidth: (f) => (f.properties.kind === 'thrust' ? 2.2 : 1.4),
        lineWidthUnits: 'pixels',
        getDashArray: (f) => (f.properties.certainty === 'inferred' ? [5, 4] : [0, 0]),
        dashJustified: true,
        pickable: true,
        ...drape,
        extensions: [dashes, onTerrain],
      }),
      new GeoJsonLayer<VeinFeature['properties']>({
        id: 'veins',
        data: DATA_URL.veins,
        visible: visible.veins,
        getLineColor: [255, 127, 14, 255],
        getLineWidth: 3,
        lineWidthUnits: 'pixels',
        pickable: true,
        ...drape,
      }),
      new GeoJsonLayer<SiteFeature['properties']>({
        id: 'sites',
        data: { type: 'FeatureCollection', features: sites } as never,
        visible: visible.sites,
        pointType: showLabels ? 'circle+text' : 'circle',
        pointRadiusUnits: 'pixels',
        pointBillboard: true,
        getFillColor: (f, { index }) => dim(SITE_STYLE[f.properties.kind].color, !lit || lit.sites.has(index)),
        getLineColor: (_f, { index }) => (lit?.sites.has(index) ? RING : dim([255, 255, 255, 255], !lit)),
        getLineWidth: (_f, { index }) => (lit?.sites.has(index) ? 3 : 1.5),
        lineWidthUnits: 'pixels',
        getPointRadius: (_f, { index }) => (lit?.sites.has(index) ? 9 : 6),
        getText: (f: SiteFeature) => f.properties.substances.replaceAll(',', ' '),
        getTextSize: 12,
        getTextPixelOffset: [0, -14],
        getTextColor: [20, 20, 20, 255],
        textOutlineWidth: 3,
        textOutlineColor: [255, 255, 255, 255],
        textFontSettings: { sdf: true },
        pickable: true,
        updateTriggers: { getFillColor: lit, getLineColor: lit, getLineWidth: lit, getPointRadius: lit },
        ...offset,
      }),
    ];

    // The cell explained in the selection panel, ringed so it can be found after a fly-to.
    const cellMarker = new ScatterplotLayer<{ position: [number, number] }>({
      id: 'selected-cell',
      data: selection?.type === 'cell' ? [{ position: [selection.lon, selection.lat] }] : [],
      getPosition: (d) => d.position,
      stroked: true,
      filled: false,
      getLineColor: RING,
      getLineWidth: 3,
      lineWidthUnits: 'pixels',
      getRadius: 70, // metres: a ring just wider than the 100 m cell
      radiusMinPixels: 8,
      ...offset,
    });
    mapLayers.push(cellMarker);

    if (!is3d) return [...mapLayers, collars];

    const terrain = new TerrainLayer({
      id: 'terrain',
      elevationData: TERRARIUM,
      elevationDecoder: terrariumDecoder(exaggeration),
      texture: PLAN_IGN,
      minZoom: 0,
      // The source is about 30 m; zoom 13 tiles (about 15 m a pixel) are enough
      // and need a quarter of the requests of zoom 14 near the camera.
      maxZoom: 13,
      operation: 'terrain+draw',
      loadOptions: { terrain: { workerUrl: terrainWorkerUrl } },
      opacity: surfaceOpacity,
    });
    // Underground traces are drawn before the terrain, so a see-through surface shows them.
    return [traces, terrain, ...mapLayers, collars];
  }, [is3d, exaggeration, surfaceOpacity, boreholes, sites, lit, visible, opacity, legend, showLabels, favMeta, selection]);

  // Where the device is: the formation under it, others within the fix's accuracy, or how far
  // it is from the mapped area.
  const here = useMemo(() => {
    if (!fix) return null;
    const code = formationAt(geologyIndex, fix.lon, fix.lat);
    // Coarse fixes are only searched nearby: a network fix's kilometre radius would list half the map.
    const reach = Math.min(fix.accuracy, NEARBY_MAX_M);
    return {
      code,
      reach,
      nearby: formationsNearby(geologyIndex, fix.lon, fix.lat, reach, code),
      awayM: code === null && meta ? distanceToBoxM(meta.bounds_wgs84, fix.lon, fix.lat) : 0,
    };
  }, [fix, geologyIndex, meta]);

  const locationLayers = useMemo(() => {
    if (!fix) return [];
    const data = [fix];
    return [
      new ScatterplotLayer<Fix>({
        id: 'you-accuracy',
        data,
        getPosition: (f) => [f.lon, f.lat],
        getRadius: (f) => f.accuracy,
        radiusUnits: 'meters',
        getFillColor: [YOU[0], YOU[1], YOU[2], 50],
        getLineColor: [YOU[0], YOU[1], YOU[2], 140],
        stroked: true,
        getLineWidth: 1,
        lineWidthUnits: 'pixels',
        // Draped in 3D, so the circle lies on the slope.
        ...{ extensions: [onTerrain], terrainDrawMode: is3d ? ('drape' as const) : ('offset' as const) },
      }),
      new ScatterplotLayer<Fix>({
        id: 'you',
        data,
        getPosition: (f) => [f.lon, f.lat],
        getRadius: 7,
        radiusUnits: 'pixels',
        getFillColor: YOU,
        getLineColor: [255, 255, 255, 255],
        stroked: true,
        getLineWidth: 2,
        lineWidthUnits: 'pixels',
        billboard: true,
        ...{ extensions: [onTerrain], terrainDrawMode: 'offset' as const },
        // Always on top: in 3D the relief would otherwise hide part of it.
        parameters: { depthCompare: 'always' },
      }),
    ];
  }, [fix, is3d]);

  const allLayers = useMemo(() => [...layers, ...locationLayers], [layers, locationLayers]);

  const onClick = (info: PickingInfo) => {
    // With the favourability layer on, a click on the ground explains that cell;
    // sites, faults, veins and boreholes still take precedence.
    const onGround = !info.layer || !info.object || info.layer.id === 'geology';
    if (visible.favourability && favMeta && evidence && onGround && info.coordinate) {
      const [lon, lat] = info.coordinate;
      const cell = cellAt(favMeta, evidence, lon, lat);
      return setSelection(cell ? { type: 'cell', cell, lon, lat } : null);
    }
    if (!info.layer || !info.object) return setSelection(null);
    if (info.layer.id.startsWith('boreholes')) return setSelection({ type: 'borehole', hole: info.object as Borehole });
    const props = (info.object as { properties?: Record<string, unknown> }).properties;
    if (!props) return setSelection(null);
    switch (info.layer.id) {
      case 'geology': {
        const p = props as GeologyFeature['properties'];
        const entry = legend.get(p.legend_code);
        return setSelection(entry ? { type: 'formation', entry, sheet: p.sheet } : null);
      }
      case 'sites':
        return setSelection({ type: 'site', site: props as SiteFeature['properties'] });
      case 'faults':
        return setSelection({ type: 'fault', fault: props as FaultFeature['properties'] });
      case 'veins':
        return setSelection({ type: 'vein', vein: props as VeinFeature['properties'] });
    }
  };

  const getTooltip = ({ object, layer }: PickingInfo) => {
    if (!object || !layer) return null;
    if (layer.id.startsWith('boreholes')) {
      const b = object as Borehole;
      return `${b.reference} · ${Math.round(b.depth)} m · ${BOREHOLE_STYLE[b.purpose].label}`;
    }
    const props = (object as { properties?: Record<string, unknown> }).properties;
    if (!props) return null;
    if (layer.id === 'geology') {
      const e = legend.get((props as GeologyFeature['properties']).legend_code);
      return e ? `${e.notation ?? ''} — ${e.description.slice(0, 90)}${e.description.length > 90 ? '…' : ''}` : null;
    }
    if (layer.id === 'sites') {
      const s = props as SiteFeature['properties'];
      return `${SITE_STYLE[s.kind].label}${s.substances ? ` (${s.substances})` : ''}`;
    }
    return (props as { description?: string }).description ?? null;
  };

  const flyTo = (target: MapViewState) =>
    setViewState({
      ...target,
      ...tilt(mode),
      transitionDuration: 1500,
      transitionInterpolator: new FlyToInterpolator(),
    });

  const fitBox = ([minLon, minLat, maxLon, maxLat]: Bbox) => {
    const pad = 0.01; // degrees, so a single point still gets a frame
    const fit = new WebMercatorViewport({ width: window.innerWidth, height: window.innerHeight }).fitBounds(
      [
        [minLon - pad, minLat - pad],
        [maxLon + pad, maxLat + pad],
      ],
      { padding: { left: PANEL_WIDTH + 30, right: 40, top: 40, bottom: 40 } },
    );
    flyTo({ longitude: fit.longitude, latitude: fit.latitude, zoom: Math.min(fit.zoom, 14) });
  };

  const showAnswer = (result: AskResult | null) => {
    setAnswer(result);
    if (result?.bbox) fitBox(result.bbox);
  };

  const pick = (target: AskTarget) => {
    if (target.type === 'model') {
      setVisible((v) => ({ ...v, favourability: true }));
      return;
    }
    if (target.type === 'cell') {
      if (selection?.type === 'cell') flyTo({ ...viewState, longitude: selection.lon, latitude: selection.lat, zoom: Math.max(viewState.zoom, 13) });
      return;
    }
    if (target.type === 'formation') {
      const entry = legend.get(target.code);
      if (entry) setSelection({ type: 'formation', entry });
      // Frame it where the answer looked: the district when the formation is mapped there.
      const box = (answer?.filters.area === 'district' && districtBounds.get(target.code)) || formationBounds.get(target.code);
      if (box) fitBox(box);
    } else if (target.type === 'borehole') {
      setSelection({ type: 'borehole', hole: target.hole });
      flyTo({ ...viewState, longitude: target.hole.lon, latitude: target.hole.lat, zoom: Math.max(viewState.zoom, 13) });
    } else {
      const site = sites[target.index];
      if (!site) return;
      setSelection({ type: 'site', site: site.properties });
      const [lon, lat] = (site.geometry as { coordinates: number[] }).coordinates;
      flyTo({ ...viewState, longitude: lon, latitude: lat, zoom: Math.max(viewState.zoom, 13) });
    }
  };

  const switchMode = (next: Mode) => {
    setMode(next);
    setViewState({
      ...viewState,
      ...tilt(next),
      transitionDuration: 800,
      transitionInterpolator: new FlyToInterpolator(),
    });
  };

  const centreOnYou = (f: Fix) =>
    flyTo({ ...viewState, longitude: f.lon, latitude: f.lat, zoom: f.accuracy > COARSE_FIX_M ? 12 : Math.max(viewState.zoom, 14) });

  // The first fix of a locate frames it, unless it is outside the mapped area: then the panel
  // says how far away it is instead of flying to an empty map.
  useEffect(() => {
    if (geo.state.status !== 'on') {
      framed.current = false;
      return;
    }
    if (framed.current || !here || here.awayM > 0) return;
    framed.current = true;
    centreOnYou(geo.state.fix);
  }, [geo.state, here]);

  const metalHoles = boreholes.filter((b) => b.purpose === 'metals').length;

  return (
    <div className="app">
      <DeckGL
        viewState={viewState}
        onViewStateChange={({ viewState: v }) => setViewState(v as MapViewState)}
        controller
        pickingRadius={5}
        layers={allLayers}
        onClick={onClick}
        getTooltip={getTooltip}
      >
        {!is3d && <BaseMap mapStyle={BASEMAP} />}
      </DeckGL>

      <aside className="panel">
        <h1>Largentière district</h1>
        <p className="subtitle">BRGM 1:50 000 geology of Ardèche, with mapped mineral occurrences and boreholes</p>
        {loading && <p className="loading">Loading geology…</p>}

        <Ask
          legend={legend}
          boreholes={boreholes}
          sites={sites}
          result={answer}
          onResult={showAnswer}
          onPick={pick}
          cell={visible.favourability && selection?.type === 'cell' ? { lon: selection.lon, lat: selection.lat, cell: selection.cell } : null}
        />

        <section>
          <h2>View</h2>
          <div className="buttons segmented">
            <button className={is3d ? '' : 'active'} onClick={() => switchMode('2d')}>
              2D map
            </button>
            <button className={is3d ? 'active' : ''} onClick={() => switchMode('3d')}>
              3D terrain
            </button>
          </div>
          {is3d && (
            <>
              <label className="slider">
                Vertical exaggeration ×{exaggeration.toFixed(1)}
                <input type="range" min={1} max={4} step={0.5} value={exaggeration} onChange={(e) => setExaggeration(Number(e.target.value))} />
              </label>
              <label className="slider">
                Surface opacity (lower it to see boreholes underground)
                <input type="range" min={0.1} max={1} step={0.05} value={surfaceOpacity} onChange={(e) => setSurfaceOpacity(Number(e.target.value))} />
              </label>
              <p className="hint">Drag to pan; right-drag or Ctrl-drag to rotate and tilt.</p>
            </>
          )}
          <div className="buttons">
            <button onClick={() => flyTo(LARGENTIERE)}>Largentière</button>
            <button onClick={() => flyTo(ARDECHE)}>All Ardèche</button>
          </div>
          <div className="buttons">
            {geo.state.status === 'off' || geo.state.status === 'error' ? (
              <button onClick={geo.start}>Locate me</button>
            ) : (
              <>
                <button disabled={!fix || (here?.awayM ?? 0) > 0} onClick={() => fix && centreOnYou(fix)}>
                  Centre on me
                </button>
                <button onClick={geo.stop}>Stop locating</button>
              </>
            )}
          </div>
          <LocationPanel
            state={geo.state}
            here={here}
            legend={legend}
            ready={geologyIndex.length > 0}
            onFormation={(entry) => setSelection({ type: 'formation', entry })}
          />
        </section>

        <section>
          <h2>Layers</h2>
          {(
            [
              ['geology', 'Geological formations'],
              ...(favMeta ? ([['favourability', 'Pb-Zn favourability (experimental)']] as const) : []),
              ['faults', 'Faults and thrusts'],
              ['veins', 'Mapped veins'],
              ['sites', 'Mineral sites and old mines'],
              ['boreholes', `Boreholes (${boreholes.length})`],
            ] as const
          ).map(([key, label]) => (
            <label key={key} className="toggle">
              <input type="checkbox" checked={visible[key]} onChange={(e) => setVisible({ ...visible, [key]: e.target.checked })} />
              {label}
            </label>
          ))}
          <label className="slider">
            Geology opacity
            <input type="range" min={0} max={1} step={0.05} value={opacity} onChange={(e) => setOpacity(Number(e.target.value))} />
          </label>
        </section>

        <section>
          <h2>Selection</h2>
          <SelectionPanel selection={selection} meta={favMeta} />
        </section>

        {visible.favourability && favMeta && (
          <section>
            <h2>Pb-Zn favourability</h2>
            <ul className="keys">
              {favMeta.classes.map((c) => (
                <li key={c.label}>
                  <span className="swatch" style={{ background: `rgb(${c.color.join(',')})` }} />
                  {c.label}
                </li>
              ))}
            </ul>
            <p className="hint">
              Ranks map cells for Largentière-type lead-zinc: Triassic host rock, nearness to the basement–cover contact, and nearness to
              faults, with weights set by hand before testing. On the Trias, it ranks the {favMeta.test.sites_on_trias} known deposits above a
              random cell (AUC {favMeta.test.within_trias_auc}, 90% interval {favMeta.test.within_trias_auc_ci90.join('–')}); being on the
              Trias does most of the work. The fault layer mostly measures the large NE-SW faults, younger than the ore. A ranking, not a
              resource estimate. Click a cell to see why it ranks where it does.
            </p>
          </section>
        )}

        <section>
          <h2>Mineral sites</h2>
          <ul className="keys">
            {Object.entries(SITE_STYLE).map(([kind, s]) => (
              <li key={kind}>
                <span className="dot" style={{ background: `rgb(${s.color.slice(0, 3).join(',')})` }} />
                {s.label}
              </li>
            ))}
          </ul>
          <p className="hint">Substance labels appear from zoom {LABEL_MIN_ZOOM}. Dashed faults are inferred; red lines are thrusts.</p>
        </section>

        <section>
          <h2>Boreholes by purpose</h2>
          <ul className="keys">
            {Object.entries(BOREHOLE_STYLE).map(([purpose, s]) => (
              <li key={purpose}>
                <span className="dot" style={{ background: `rgb(${s.color.slice(0, 3).join(',')})` }} />
                {s.label}
              </li>
            ))}
          </ul>
          <p className="hint">
            {boreholes.length} holes with a recorded depth, {metalHoles} drilled for metals. Traces are drawn vertical to the depth reached:
            the public data has no downhole survey or rock log.
          </p>
        </section>

        <footer>
          Data © BRGM: {meta ? <a href={meta.source_url} title={meta.source}>BD Charm-50</a> : 'BD Charm-50'}
          {meta?.source_updated && <> (version of {meta.source_updated})</>}, Ardèche, and Gard for the favourability layer; boreholes
          Banque du sous-sol{meta?.boreholes_retrieved && <> (retrieved {meta.boreholes_retrieved})</>}; Licence Ouverte 2.0. Basemap and
          hillshade © IGN; terrain Terrarium tiles (AWS Open Data), produced using Copernicus data and information funded by the European
          Union, EU-DEM layers.
          {meta && <> Built {meta.built}.</>}
        </footer>
      </aside>
    </div>
  );
}

function LocationPanel({
  state,
  here,
  legend,
  ready,
  onFormation,
}: {
  state: ReturnType<typeof useGeolocation>['state'];
  here: { code: number | null; reach: number; nearby: number[]; awayM: number } | null;
  legend: Map<number, LegendEntry>;
  ready: boolean;
  onFormation: (entry: LegendEntry) => void;
}) {
  if (state.status === 'off') return null;
  if (state.status === 'error') return <p className="error">{state.message}</p>;
  const privacy = <p className="hint">Your position stays in this page: it is not stored or sent anywhere.</p>;
  if (state.status === 'asking' || !here) return <><p className="hint">Finding your position…</p>{privacy}</>;
  const { fix } = state;
  const metres = (m: number) => (m < 1000 ? `${Math.round(m)} m` : `${(m / 1000).toFixed(1)} km`);
  const chip = (code: number) => {
    const e = legend.get(code);
    if (!e) return null;
    return (
      <button key={code} className="cite" title={e.description} onClick={() => onFormation(e)}>
        <span className="swatch" style={{ background: e.color ?? 'transparent' }} />
        {e.notation ?? code}
      </button>
    );
  };
  let body;
  if (here.awayM > 0) {
    const km = here.awayM / 1000;
    body = <p>You are about {km < 10 ? km.toFixed(1) : Math.round(km).toLocaleString('en')} km from the mapped area, which covers Ardèche.</p>;
  } else if (!ready) {
    body = <p className="hint">Loading geology…</p>;
  } else if (here.code === null) {
    body = <p>No formation is mapped at your position.</p>;
  } else {
    const e = legend.get(here.code);
    body = (
      <>
        <p>You are on {chip(here.code)}</p>
        {e && <p className="hint">{e.description.length > 140 ? `${e.description.slice(0, 140)}…` : e.description}</p>}
        {here.nearby.length > 0 && (
          <p>
            Within {metres(here.reach)} you could also be on {here.nearby.map(chip)}
          </p>
        )}
      </>
    );
  }
  return (
    <div className="you">
      {body}
      <p className="hint">
        Position ±{metres(fix.accuracy)}
        {fix.accuracy > COARSE_FIX_M && ': probably from Wi-Fi or the network, not GPS'}.
        {here.code !== null && ' Contacts on the 1:50 000 map are placed to about 20–50 m.'}
      </p>
      {privacy}
    </div>
  );
}

function SelectionPanel({ selection, meta }: { selection: Selection | null; meta: FavourabilityMeta | null }) {
  if (!selection) return <p className="hint">Click a formation, fault, vein, site or borehole.</p>;
  switch (selection.type) {
    case 'cell':
      return meta ? <CellPanel cell={selection.cell} meta={meta} /> : null;
    case 'formation': {
      const e = selection.entry;
      return (
        <div>
          <p>
            <span className="swatch" style={{ background: e.color ?? 'transparent' }} /> <strong>{e.notation}</strong>
          </p>
          <p>{e.description}</p>
          <p className="hint">
            {e.polygons} polygons, {e.area_km2} km² in Ardèche{selection.sheet ? ` · map sheet ${selection.sheet}` : ''}
          </p>
        </div>
      );
    }
    case 'site': {
      const s = selection.site;
      return (
        <div>
          <p>
            <strong>{SITE_STYLE[s.kind].label}</strong>
          </p>
          <p>{s.description}</p>
          {s.substances && <p>Substances: {s.substances.replaceAll(',', ', ')}</p>}
          {s.attr && <p className="hint">BRGM attribute: {s.attr}</p>}
        </div>
      );
    }
    case 'fault':
      return <p>{selection.fault.description}</p>;
    case 'vein':
      return <p>{selection.vein.description}</p>;
    case 'borehole': {
      const b = selection.hole;
      return (
        <div>
          <p>
            <strong>{b.reference}</strong> · {b.nature.toLowerCase()}
          </p>
          <p>
            {BOREHOLE_STYLE[b.purpose].label}
            {b.substances.length > 0 && ` (${b.substances.join(', ')})`}
          </p>
          <p>
            Depth reached {Math.round(b.depth)} m from a collar at {Math.round(b.collar_z)} m
            {b.collar_z_source === 'bdalti' && ' (elevation from the IGN model, not surveyed)'}.
          </p>
          <p className="hint">
            {[b.place, b.commune, b.date].filter(Boolean).join(' · ')}
            {b.has_log && ' · geological log on file'}
            {b.inclined && ' · inclined hole, drawn vertical'}
          </p>
          {b.fiche && (
            <p>
              <a href={b.fiche} target="_blank" rel="noreferrer">
                InfoTerre record
              </a>
            </p>
          )}
        </div>
      );
    }
  }
}

function CellPanel({ cell, meta }: { cell: Cell; meta: FavourabilityMeta }) {
  const w = meta.weights;
  const km = (reach: number, membership: number) => {
    if (membership <= 0) return `more than ${reach / 1000} km`;
    const d = ((1 - membership) * reach) / 1000;
    return d < 0.1 ? 'less than 0.1 km' : `about ${d.toFixed(1)} km`;
  };
  const rows = [
    {
      label: 'Host rock',
      value: w.host * (cell.trias ? 1 : 0),
      max: w.host,
      why: cell.trias ? 'on a Triassic formation' : 'not on the Trias',
    },
    {
      label: 'Basement–cover contact',
      value: w.contact * cell.contact,
      max: w.contact,
      why: `${km(meta.contact_reach_m, cell.contact)} away`,
    },
    { label: 'Faults', value: w.faults * cell.faults, max: w.faults, why: `nearest mapped fault ${km(meta.fault_reach_m, cell.faults)} away` },
  ];
  const pct = cell.top * 100;
  return (
    <div className="cell">
      <p>
        <strong>Favourability {cell.score.toFixed(2)}</strong> of 1 ·{' '}
        {pct < 0.1 ? 'top 0.1%' : `top ${pct < 10 ? pct.toFixed(1) : Math.round(pct)}%`} of the map
        {cell.className ? '' : ' (not shaded)'}
      </p>
      {rows.map((r) => (
        <div key={r.label} className="contribution">
          <div className="contribution-label">
            <span>{r.label}</span>
            <span>
              {r.value.toFixed(2)} / {r.max}
            </span>
          </div>
          <div className="bar">
            <div style={{ width: `${(r.value / r.max) * 100}%` }} />
          </div>
          <p className="hint">{r.why}</p>
        </div>
      ))}
      <p className="hint">100 m cell; distances are from the 1:50 000 map. Deposits under younger cover are not represented.</p>
    </div>
  );
}
