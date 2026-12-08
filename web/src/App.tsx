import { useEffect, useMemo, useState } from 'react';
import DeckGL from '@deck.gl/react';
import { FlyToInterpolator, type MapViewState, type PickingInfo } from '@deck.gl/core';
import { GeoJsonLayer } from '@deck.gl/layers';
import { PathStyleExtension, type PathStyleExtensionProps } from '@deck.gl/extensions';
import { Map as BaseMap } from 'react-map-gl/maplibre';
import type { StyleSpecification } from 'maplibre-gl';
import {
  DATA_URL,
  SITE_STYLE,
  hexToRgba,
  type FaultFeature,
  type GeologyFeature,
  type LegendEntry,
  type Metadata,
  type SiteFeature,
  type VeinFeature,
} from './data';

const LARGENTIERE: MapViewState = { longitude: 4.2939, latitude: 44.542, zoom: 12, pitch: 0, bearing: 0 };
const ARDECHE: MapViewState = { longitude: 4.37, latitude: 44.8, zoom: 8.6, pitch: 0, bearing: 0 };
const LABEL_MIN_ZOOM = 11;

// IGN Géoplateforme open WMTS: Plan IGN v2 plus hillshade, no API key.
const ign = (layer: string, style = 'normal') =>
  `https://data.geopf.fr/wmts?SERVICE=WMTS&REQUEST=GetTile&VERSION=1.0.0&LAYER=${layer}&STYLE=${style}&FORMAT=image/png&TILEMATRIXSET=PM&TILEMATRIX={z}&TILEROW={y}&TILECOL={x}`;
const BASEMAP: StyleSpecification = {
  version: 8,
  sources: {
    plan: { type: 'raster', tiles: [ign('GEOGRAPHICALGRIDSYSTEMS.PLANIGNV2')], tileSize: 256, maxzoom: 19, attribution: '© IGN' },
    relief: { type: 'raster', tiles: [ign('ELEVATION.ELEVATIONGRIDCOVERAGE.SHADOW', 'estompage_grayscale')], tileSize: 256, maxzoom: 15 },
  },
  layers: [
    { id: 'plan', type: 'raster', source: 'plan', paint: { 'raster-saturation': -0.6 } },
    { id: 'relief', type: 'raster', source: 'relief', paint: { 'raster-opacity': 0.35 } },
  ],
};

type Visible = { geology: boolean; faults: boolean; veins: boolean; sites: boolean };
type Selection =
  | { type: 'formation'; entry: LegendEntry; sheet: number }
  | { type: 'site'; site: SiteFeature['properties'] }
  | { type: 'fault'; fault: FaultFeature['properties'] }
  | { type: 'vein'; vein: VeinFeature['properties'] };

export default function App() {
  const [viewState, setViewState] = useState<MapViewState>(LARGENTIERE);
  const [legend, setLegend] = useState<Map<number, LegendEntry>>(new Map());
  const [meta, setMeta] = useState<Metadata | null>(null);
  const [visible, setVisible] = useState<Visible>({ geology: true, faults: true, veins: true, sites: true });
  const [opacity, setOpacity] = useState(0.7);
  const [selection, setSelection] = useState<Selection | null>(null);
  const [loading, setLoading] = useState(true);

  useEffect(() => {
    fetch(DATA_URL.legend)
      .then((r) => r.json() as Promise<LegendEntry[]>)
      .then((rows) => setLegend(new Map(rows.map((row) => [row.legend_code, row]))));
    fetch(DATA_URL.metadata)
      .then((r) => r.json() as Promise<Metadata>)
      .then(setMeta);
  }, []);

  const showLabels = viewState.zoom >= LABEL_MIN_ZOOM;

  const layers = useMemo(
    () => [
      new GeoJsonLayer<GeologyFeature['properties']>({
        id: 'geology',
        data: DATA_URL.geology,
        visible: visible.geology,
        opacity,
        filled: true,
        stroked: true,
        getFillColor: (f) => hexToRgba(legend.get(f.properties.legend_code)?.color ?? null),
        getLineColor: [60, 60, 60, 90],
        lineWidthMinPixels: 0.4,
        pickable: true,
        autoHighlight: true,
        highlightColor: [255, 255, 255, 90],
        onDataLoad: () => setLoading(false),
        updateTriggers: { getFillColor: legend },
      }),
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
        extensions: [new PathStyleExtension({ dash: true })],
        pickable: true,
      }),
      new GeoJsonLayer<VeinFeature['properties']>({
        id: 'veins',
        data: DATA_URL.veins,
        visible: visible.veins,
        getLineColor: [255, 127, 14, 255],
        getLineWidth: 3,
        lineWidthUnits: 'pixels',
        pickable: true,
      }),
      new GeoJsonLayer<SiteFeature['properties']>({
        id: 'sites',
        data: DATA_URL.sites,
        visible: visible.sites,
        pointType: showLabels ? 'circle+text' : 'circle',
        getPointRadius: 6,
        pointRadiusUnits: 'pixels',
        getFillColor: (f) => SITE_STYLE[f.properties.kind].color,
        getLineColor: [255, 255, 255, 255],
        lineWidthMinPixels: 1.5,
        getText: (f: SiteFeature) => f.properties.substances.replaceAll(',', ' '),
        getTextSize: 12,
        getTextPixelOffset: [0, -14],
        getTextColor: [20, 20, 20, 255],
        textOutlineWidth: 3,
        textOutlineColor: [255, 255, 255, 255],
        textFontSettings: { sdf: true },
        pickable: true,
      }),
    ],
    [visible, opacity, legend, showLabels],
  );

  const onClick = (info: PickingInfo) => {
    const props = (info.object as { properties?: Record<string, unknown> } | undefined)?.properties;
    if (!props || !info.layer) return setSelection(null);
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
    const props = (object as { properties?: Record<string, unknown> } | undefined)?.properties;
    if (!props || !layer) return null;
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
    setViewState({ ...target, transitionDuration: 1500, transitionInterpolator: new FlyToInterpolator() });

  return (
    <div className="app">
      <DeckGL
        viewState={viewState}
        onViewStateChange={({ viewState: v }) => setViewState(v as MapViewState)}
        controller
        layers={layers}
        onClick={onClick}
        getTooltip={getTooltip}
      >
        <BaseMap mapStyle={BASEMAP} />
      </DeckGL>

      <aside className="panel">
        <h1>Largentière district</h1>
        <p className="subtitle">BRGM 1:50 000 geology of Ardèche, with mapped mineral occurrences</p>
        {loading && <p className="loading">Loading geology…</p>}

        <section>
          <h2>Layers</h2>
          {(
            [
              ['geology', 'Geological formations'],
              ['faults', 'Faults and thrusts'],
              ['veins', 'Mapped veins'],
              ['sites', 'Mineral sites and old mines'],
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
          <div className="buttons">
            <button onClick={() => flyTo(LARGENTIERE)}>Largentière</button>
            <button onClick={() => flyTo(ARDECHE)}>All Ardèche</button>
          </div>
        </section>

        <section>
          <h2>Selection</h2>
          <SelectionPanel selection={selection} />
        </section>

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

        <footer>
          Data: {meta ? <a href={meta.source_url}>{meta.source}</a> : 'BRGM BD Charm-50'}; basemap and hillshade © IGN.
          {meta && <> Built {meta.built}.</>}
        </footer>
      </aside>
    </div>
  );
}

function SelectionPanel({ selection }: { selection: Selection | null }) {
  if (!selection) return <p className="hint">Click a formation, fault, vein or site.</p>;
  switch (selection.type) {
    case 'formation': {
      const e = selection.entry;
      return (
        <div>
          <p>
            <span className="swatch" style={{ background: e.color ?? 'transparent' }} /> <strong>{e.notation}</strong>
          </p>
          <p>{e.description}</p>
          <p className="hint">
            {e.polygons} polygons, {e.area_km2} km² in Ardèche · map sheet {selection.sheet}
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
  }
}
