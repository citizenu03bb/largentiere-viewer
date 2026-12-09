import type { LegendEntry } from './data';
import { COARSE_FIX_M, formatDistance, type Here } from './locate';
import type { useGeolocation } from './useGeolocation';

type Props = {
  state: ReturnType<typeof useGeolocation>['state'];
  /** Null until the geology is loaded: there is nothing to place the fix on. */
  here: Here | null;
  legend: Map<number, LegendEntry>;
  onFormation: (entry: LegendEntry) => void;
};

export default function LocationPanel({ state, here, legend, onFormation }: Props) {
  if (state.status === 'off') return null;
  if (state.status === 'error') return <p className="error">{state.message}</p>;
  const privacy = <p className="hint">Your position stays in this page: it is not stored or sent anywhere.</p>;
  if (state.status === 'asking') return <><p className="hint">Finding your position…</p>{privacy}</>;
  if (!here) return <><p className="hint">Loading geology…</p>{privacy}</>;
  const { fix } = state;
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
  const nearby = here.nearby.length > 0 && (
    <p>
      Within {formatDistance(here.reach)} you could {here.code === null ? '' : 'also '}be on {here.nearby.map(chip)}
    </p>
  );
  let body;
  if (here.code === null) {
    body = (
      <>
        {here.awayM > 0 && !here.mapped && <p>You are about {formatDistance(here.awayM)} from the mapped area, which covers Ardèche.</p>}
        {here.awayM > 0 && here.mapped && <p>No formation is mapped at your position, {formatDistance(here.awayM)} from the nearest.</p>}
        {here.awayM === 0 && <p>No formation is mapped at your position.</p>}
        {nearby}
      </>
    );
  } else {
    const e = legend.get(here.code);
    body = (
      <>
        <p>You are on {chip(here.code)}</p>
        {e && <p className="hint">{e.description.length > 140 ? `${e.description.slice(0, 140)}…` : e.description}</p>}
        {nearby}
      </>
    );
  }
  return (
    <div className="you">
      {body}
      <p className="hint">
        Position ±{formatDistance(fix.accuracy)}
        {fix.accuracy > COARSE_FIX_M && ': probably from Wi-Fi or the network, not GPS'}.
        {here.code !== null && ' Contacts on the 1:50 000 map are placed to about 20–50 m.'}
      </p>
      {privacy}
    </div>
  );
}
