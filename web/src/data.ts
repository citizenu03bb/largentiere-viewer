import type { Feature, Geometry } from 'geojson';

export type LegendEntry = {
  legend_code: number;
  notation: string | null;
  description: string;
  color: string | null;
  polygons: number;
  area_km2: number;
};

export type Metadata = {
  department: string;
  built: string;
  bounds_wgs84: [number, number, number, number];
  source: string;
  source_url: string;
  licence: string;
};

export type GeologyProps = { legend_code: number; notation: string | null; sheet: number };
export type FaultProps = { kind: 'fault' | 'thrust' | 'strike_slip'; certainty: 'observed' | 'inferred'; description: string };
export type SiteKind = 'vein' | 'stockwork' | 'stratiform' | 'occurrence' | 'placer' | 'old_mine' | 'mine_shaft';
export type SiteProps = { kind: SiteKind; description: string; substances: string; attr: string | null };
export type VeinProps = { description: string };

export type GeologyFeature = Feature<Geometry, GeologyProps>;
export type FaultFeature = Feature<Geometry, FaultProps>;
export type SiteFeature = Feature<Geometry, SiteProps>;
export type VeinFeature = Feature<Geometry, VeinProps>;

export const DATA_URL = {
  geology: '/data/geology.geojson',
  faults: '/data/faults.geojson',
  sites: '/data/mineral_sites.geojson',
  veins: '/data/veins.geojson',
  legend: '/data/legend.json',
  metadata: '/data/metadata.json',
} as const;

export type RGBA = [number, number, number, number];

export const SITE_STYLE: Record<SiteKind, { label: string; color: RGBA }> = {
  stratiform: { label: 'Stratiform deposit', color: [214, 39, 40, 255] },
  vein: { label: 'Mineralised vein', color: [255, 127, 14, 255] },
  stockwork: { label: 'Stockwork', color: [255, 187, 120, 255] },
  occurrence: { label: 'Mineral occurrence', color: [148, 103, 189, 255] },
  placer: { label: 'Placer (alluvial)', color: [188, 189, 34, 255] },
  old_mine: { label: 'Old underground working', color: [31, 31, 31, 255] },
  mine_shaft: { label: 'Mine shaft', color: [90, 90, 90, 255] },
};

export function hexToRgba(hex: string | null, alpha = 255): RGBA {
  if (!hex) return [200, 200, 200, 0];
  const n = Number.parseInt(hex.slice(1), 16);
  return [(n >> 16) & 255, (n >> 8) & 255, n & 255, alpha];
}
