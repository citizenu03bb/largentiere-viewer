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
  source_updated?: string;
  boreholes_retrieved?: string | null;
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

// Data sits under the app's base path ('/' in dev, '/largentiere-viewer/' on GitHub Pages).
const DATA = `${import.meta.env.BASE_URL}data`;

export const DATA_URL = {
  geology: `${DATA}/geology.geojson`,
  faults: `${DATA}/faults.geojson`,
  sites: `${DATA}/mineral_sites.geojson`,
  veins: `${DATA}/veins.geojson`,
  boreholes: `${DATA}/boreholes.json`,
  legend: `${DATA}/legend.json`,
  metadata: `${DATA}/metadata.json`,
} as const;

export type RGBA = [number, number, number, number];

export type BoreholePurpose = 'metals' | 'water' | 'geothermal' | 'geotechnical' | 'geology' | 'other';
export type Borehole = {
  id: string;
  reference: string;
  lon: number;
  lat: number;
  collar_z: number;
  collar_z_source: 'zsol' | 'bdalti';
  depth: number;
  nature: string;
  purpose: BoreholePurpose;
  substances: string[];
  place: string;
  commune: string;
  date: string;
  has_log: boolean;
  inclined: boolean;
  fiche: string;
};

export const BOREHOLE_STYLE: Record<BoreholePurpose, { label: string; color: RGBA }> = {
  metals: { label: 'Metal exploration (Pb-Zn-Ag…)', color: [214, 39, 40, 255] },
  water: { label: 'Water', color: [31, 119, 180, 255] },
  geothermal: { label: 'Geothermal', color: [227, 119, 194, 255] },
  geotechnical: { label: 'Geotechnical', color: [127, 127, 127, 255] },
  geology: { label: 'Geological survey', color: [44, 160, 44, 255] },
  other: { label: 'Other or unknown', color: [140, 86, 75, 255] },
};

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
