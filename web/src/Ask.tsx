import { useEffect, useState, type FormEvent, type ReactNode } from 'react';
import { BOREHOLE_STYLE, SITE_STYLE, type Borehole, type LegendEntry, type SiteFeature } from './data';

export type AskResult = {
  question: string;
  answer: string;
  formations: number[];
  boreholes: string[];
  sites: number[];
  bbox: [number, number, number, number] | null;
  filters: { boreholes: string | null; sites: string | null; area: string; favourability?: boolean; cell?: boolean };
  notes?: string[];
  model: string;
  timings: Record<string, number>;
};

export type AskTarget =
  | { type: 'formation'; code: number }
  | { type: 'borehole'; hole: Borehole }
  | { type: 'site'; index: number }
  | { type: 'model' }
  | { type: 'cell' };

const EXAMPLES = [
  'Which rocks host the lead-zinc mineralisation around Largentière?',
  'Which boreholes are deeper than 500 m, and why were they drilled?',
  'Où trouve-t-on de la barytine en Ardèche ?',
];
const FAVOURABILITY_EXAMPLE = 'Which formations rank highest for lead-zinc favourability, and why?';
const CELL_EXAMPLE = 'Why does the selected cell rank where it does?';
const CITATION = /\[(F|B|S|M|C)-([A-Za-z0-9_/]+)\]/g;

type Props = {
  legend: Map<number, LegendEntry>;
  boreholes: Borehole[];
  sites: SiteFeature[];
  result: AskResult | null;
  onResult: (result: AskResult | null) => void;
  onPick: (target: AskTarget) => void;
  /** The cell selected on the favourability layer, sent with the question. */
  cell: { lon: number; lat: number } | null;
};

/** Ask the map: shown only when the local question server answers on /api. */
export default function Ask({ legend, boreholes, sites, result, onResult, onPick, cell }: Props) {
  const [available, setAvailable] = useState<string | null>(null);
  const [favourability, setFavourability] = useState(false);
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<string | null>(null);

  useEffect(() => {
    // The static GitHub Pages build has no question server: don't probe for one.
    if (import.meta.env.VITE_STATIC) return;
    fetch('/api/health')
      .then((r) => (r.ok ? r.json() : null))
      .then((h: { ok: boolean; model: string; favourability?: boolean } | null) => {
        setAvailable(h?.ok ? h.model : null);
        setFavourability(Boolean(h?.favourability));
      })
      .catch(() => setAvailable(null));
  }, []);

  if (!available) return null;

  const ask = async (q: string) => {
    if (q.trim().length < 3 || busy) return;
    setQuestion(q);
    setBusy(true);
    setError(null);
    onResult(null);
    try {
      const r = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cell ? { question: q, cell } : { question: q }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `HTTP ${r.status}`);
      onResult((await r.json()) as AskResult);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
    } finally {
      setBusy(false);
    }
  };

  const submit = (e: FormEvent) => {
    e.preventDefault();
    void ask(question);
  };

  const chip = (kind: string, ref: string, key: number): ReactNode => {
    if (kind === 'M') {
      return (
        <button key={key} className="cite" title="Expert-weighted favourability model (see the layer's legend)" onClick={() => onPick({ type: 'model' })}>
          favourability model
        </button>
      );
    }
    if (kind === 'C') {
      return (
        <button key={key} className="cite" title="The cell selected on the map" onClick={() => onPick({ type: 'cell' })}>
          selected cell
        </button>
      );
    }
    if (kind === 'F') {
      const entry = legend.get(Number(ref));
      return (
        <button key={key} className="cite formation" title={entry?.description} onClick={() => onPick({ type: 'formation', code: Number(ref) })}>
          <span className="swatch" style={{ background: entry?.color ?? 'transparent' }} />
          {entry?.notation ?? `formation ${ref}`}
        </button>
      );
    }
    if (kind === 'B') {
      const hole = boreholes.find((b) => b.id === ref);
      if (!hole) return null;
      return (
        <button key={key} className="cite" title={BOREHOLE_STYLE[hole.purpose].label} onClick={() => onPick({ type: 'borehole', hole })}>
          {hole.reference} · {Math.round(hole.depth)} m
        </button>
      );
    }
    const site = sites[Number(ref)];
    return (
      <button key={key} className="cite" title={site?.properties.description} onClick={() => onPick({ type: 'site', index: Number(ref) })}>
        {site ? `${SITE_STYLE[site.properties.kind].label}${site.properties.substances ? ` ${site.properties.substances}` : ''}` : `site ${ref}`}
      </button>
    );
  };

  const renderAnswer = (text: string) => {
    const parts: ReactNode[] = [];
    let last = 0;
    for (const m of text.matchAll(CITATION)) {
      parts.push(text.slice(last, m.index));
      parts.push(chip(m[1], m[2], m.index ?? 0));
      last = (m.index ?? 0) + m[0].length;
    }
    parts.push(text.slice(last));
    return parts;
  };

  return (
    <section className="ask">
      <h2>Ask the map</h2>
      <form onSubmit={submit}>
        <textarea
          value={question}
          rows={2}
          placeholder="Ask about the rocks, boreholes or mineral sites…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            if (e.key === 'Enter' && !e.shiftKey) submit(e);
          }}
        />
        <div className="buttons">
          <button type="submit" disabled={busy || question.trim().length < 3}>
            {busy ? 'Thinking…' : 'Ask'}
          </button>
          {result && (
            <button type="button" onClick={() => onResult(null)}>
              Clear
            </button>
          )}
        </div>
      </form>
      {!result && !busy && (
        <div className="examples">
          {[...EXAMPLES, ...(favourability ? [cell ? CELL_EXAMPLE : FAVOURABILITY_EXAMPLE] : [])].map((q) => (
            <button key={q} onClick={() => void ask(q)}>
              {q}
            </button>
          ))}
        </div>
      )}
      {busy && <p className="hint">A local model reads the map data; this takes about 20 s.</p>}
      {error && <p className="error">{error}</p>}
      {result && (
        <div className="answer">
          <p>{renderAnswer(result.answer)}</p>
          {result.notes?.map((n) => (
            <p key={n} className="note">
              {n}
            </p>
          ))}
          <p className="hint">
            Searched {result.filters.area === 'district' ? 'the district' : 'all of Ardèche'}
            {result.filters.favourability && <> · favourability{result.filters.cell ? ', selected cell' : ''}</>}
            {result.filters.boreholes && <> · boreholes: {result.filters.boreholes}</>}
            {result.filters.sites && <> · sites: {result.filters.sites}</>}
            {'. '}
            Matched {result.boreholes.length} boreholes and {result.sites.length} sites, highlighted on the map. Answered by {result.model} from
            the map data only, in {Object.values(result.timings).reduce((a, b) => a + b, 0).toFixed(0)} s: check the cited items.
          </p>
        </div>
      )}
    </section>
  );
}
