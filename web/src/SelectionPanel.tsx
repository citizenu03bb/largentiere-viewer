import { BOREHOLE_STYLE, SITE_STYLE, type Borehole, type FaultFeature, type LegendEntry, type SiteFeature, type VeinFeature } from './data';
import type { Cell, FavourabilityMeta } from './favourability';
import { pyFixed, pyG } from './ask/py';

export type Selection =
  | { type: 'formation'; entry: LegendEntry; sheet?: number }
  | { type: 'site'; site: SiteFeature['properties'] }
  | { type: 'fault'; fault: FaultFeature['properties'] }
  | { type: 'vein'; vein: VeinFeature['properties'] }
  | { type: 'borehole'; hole: Borehole }
  | { type: 'cell'; cell: Cell; lon: number; lat: number };

export default function SelectionPanel({ selection, meta }: { selection: Selection | null; meta: FavourabilityMeta | null }) {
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
    if (membership <= 0) return `more than ${pyG(reach / 1000)} km`;
    const d = ((1 - membership) * reach) / 1000;
    return d < 0.1 ? 'less than 0.1 km' : `about ${pyFixed(d, 1)} km`;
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
        <strong>Favourability {pyFixed(cell.score, 2)}</strong> of 1 ·{' '}
        {pct < 0.1 ? 'top 0.1%' : `top ${pct < 10 ? pyFixed(pct, 1) : Math.round(pct)}%`} of the map
        {cell.className ? '' : ' (not shaded)'}
      </p>
      {rows.map((r) => (
        <div key={r.label} className="contribution">
          <div className="contribution-label">
            <span>{r.label}</span>
            <span>
              {pyFixed(r.value, 2)} / {r.max}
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
