// The engine's view of the map data, from the files the app already loads plus ask_index.json
// (host formations, district areas and bounds, precomputed by the pipeline).
import type { Borehole, LegendEntry, SiteFeature } from '../data';
import type { AskData, FavMeta, HoleRecord, SiteRecord } from './engine';

export type AskIndex = {
  district: [number, number, number, number];
  host: { boreholes: Record<string, number | null>; sites: (number | null)[] };
  district_area_km2: Record<string, number>;
  district_bounds: Record<string, [number, number, number, number]>;
};

export const ASK_INDEX_URL = `${import.meta.env.BASE_URL}data/ask_index.json`;

export function buildAskData(
  legend: LegendEntry[], boreholes: Borehole[], sites: SiteFeature[], index: AskIndex, fav: FavMeta | null, search: AskData['search'],
): AskData {
  const holes: HoleRecord[] = boreholes.map((h) => ({ ...h, formation: index.host.boreholes[h.id] ?? null }));
  const siteRecords: SiteRecord[] = sites.map((f, i) => {
    const [lon, lat] = (f.geometry as GeoJSON.Point).coordinates;
    return {
      index: i, lon, lat, kind: f.properties.kind, description: f.properties.description,
      substances: (f.properties.substances || '').split(',').filter(Boolean), formation: index.host.sites[i] ?? null,
    };
  });
  return {
    legend: new Map(legend.map((e) => [e.legend_code, { notation: e.notation, description: e.description }])),
    boreholes: holes,
    sites: siteRecords,
    districtArea: new Map(Object.entries(index.district_area_km2).map(([k, v]) => [Number(k), v])),
    districtBounds: new Map(Object.entries(index.district_bounds).map(([k, v]) => [Number(k), v])),
    fav,
    search,
  };
}
