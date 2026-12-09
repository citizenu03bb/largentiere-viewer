import { useEffect, useRef, useState, type FormEvent, type ReactNode } from 'react';
import { askInBrowser, type SelectedCell } from './ask/browserAsk';
import { BrowserModel, checkSupport } from './ask/browserModel';
import { MODEL_BYTES, modelCached, removeModel } from './ask/opfs';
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
  cell: SelectedCell | null;
};

// Where questions go: the local Python server (development), or a model in this browser.
type Backend =
  | { kind: 'probing' }
  | { kind: 'server'; model: string; favourability: boolean }
  | { kind: 'browser'; state: 'off' | 'loading' | 'ready'; cached: boolean; loaded: number }
  | { kind: 'unsupported'; reason: string };

const OPT_IN_KEY = 'ask-browser-model'; // 'on' once the visitor has loaded the model here
const GB = (bytes: number) => (bytes / 1e9).toFixed(1);

/**
 * Ask the map. With the local question server (/api, development) it asks that; otherwise it
 * offers to run Gemma 4 E2B in this browser, a 3.7 GB download the visitor opts into.
 */
export default function Ask({ legend, boreholes, sites, result, onResult, onPick, cell }: Props) {
  const [backend, setBackend] = useState<Backend>({ kind: 'probing' });
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState<false | 'plan' | 'answer'>(false);
  const [streamed, setStreamed] = useState('');
  const [error, setError] = useState<string | null>(null);
  const model = useRef<BrowserModel | null>(null);

  useEffect(() => {
    let cancelled = false;
    const browser = async () => {
      const support = await checkSupport();
      if (cancelled) return;
      if (!support.ok) return setBackend({ kind: 'unsupported', reason: support.reason });
      const cached = await modelCached();
      if (cancelled) return;
      setBackend({ kind: 'browser', state: 'off', cached, loaded: 0 });
      if (cached && localStorage.getItem(OPT_IN_KEY) === 'on') void loadModel();
    };
    // The static GitHub Pages build has no question server: don't probe for one.
    if (import.meta.env.VITE_STATIC) void browser();
    else
      fetch('/api/health')
        .then((r) => (r.ok ? r.json() : null))
        .then((h: { ok: boolean; model: string; favourability?: boolean } | null) => {
          if (cancelled) return;
          if (h?.ok) setBackend({ kind: 'server', model: h.model, favourability: Boolean(h.favourability) });
          else void browser();
        })
        .catch(() => void browser());
    return () => {
      cancelled = true;
      model.current?.dispose();
      model.current = null;
    };
  }, []);

  const loadModel = async () => {
    setError(null);
    setBackend((b) => (b.kind === 'browser' ? { ...b, state: 'loading', loaded: 0 } : b));
    const m = (model.current ??= new BrowserModel());
    try {
      await m.load((loaded) => setBackend((b) => (b.kind === 'browser' ? { ...b, loaded } : b)));
      localStorage.setItem(OPT_IN_KEY, 'on');
      setBackend((b) => (b.kind === 'browser' ? { ...b, state: 'ready', cached: true } : b));
    } catch (e) {
      model.current = null;
      setError(`Could not load the model: ${e instanceof Error ? e.message : String(e)}`);
      setBackend((b) => (b.kind === 'browser' ? { ...b, state: 'off' } : b));
    }
  };

  const unloadModel = async (remove: boolean) => {
    model.current?.dispose();
    model.current = null;
    localStorage.removeItem(OPT_IN_KEY);
    if (remove) await removeModel();
    setBackend((b) => (b.kind === 'browser' ? { ...b, state: 'off', cached: remove ? false : b.cached } : b));
  };

  if (backend.kind === 'probing') return null;
  if (backend.kind === 'unsupported') {
    return (
      <section className="ask">
        <h2>Ask the map</h2>
        <p className="hint">Questions in plain language need a model running in the browser. {backend.reason}</p>
      </section>
    );
  }
  if (backend.kind === 'browser' && backend.state !== 'ready') {
    const pct = Math.min(100, (backend.loaded / MODEL_BYTES) * 100);
    return (
      <section className="ask">
        <h2>Ask the map <span className="badge">experimental</span></h2>
        <p className="hint">
          Ask about the rocks, boreholes and mineral sites in plain language. A small language model (Google's Gemma 4 E2B) runs in this
          browser on your GPU: your questions stay on this computer. It answers only from the map data, with links to what it cites, and
          takes about 20 s a question.
        </p>
        {backend.state === 'off' ? (
          <>
            <p className="hint">
              {backend.cached
                ? 'The model is already stored in this browser.'
                : `The first use downloads ${GB(MODEL_BYTES)} GB, kept in this browser for next time.`}{' '}
              It needs about 3 GB of free GPU memory.
            </p>
            <div className="buttons">
              <button type="button" className="primary" onClick={() => void loadModel()}>
                {backend.cached ? 'Load the model' : `Download the model (${GB(MODEL_BYTES)} GB)`}
              </button>
              {backend.cached && (
                <button type="button" onClick={() => void unloadModel(true)}>
                  Delete it
                </button>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="progress" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
              <div style={{ width: `${backend.cached ? 100 : pct}%` }} />
            </div>
            <p className="hint">
              {backend.cached || backend.loaded >= MODEL_BYTES * 0.99
                ? 'Loading the model onto the GPU…'
                : `Downloading ${GB(backend.loaded)} of ${GB(MODEL_BYTES)} GB. You can keep using the map.`}
            </p>
          </>
        )}
        {error && <p className="error">{error}</p>}
      </section>
    );
  }

  const favourability = backend.kind === 'server' ? backend.favourability : true;

  const ask = async (q: string) => {
    if (q.trim().length < 3 || busy) return;
    setQuestion(q);
    setBusy('plan');
    setStreamed('');
    setError(null);
    onResult(null);
    try {
      if (backend.kind === 'browser') {
        if (!model.current?.loaded) throw new Error('The model is not loaded.');
        onResult(
          await askInBrowser(model.current, q.trim(), legend, boreholes, sites, cell, (text) => {
            setBusy('answer');
            setStreamed(text);
          }),
        );
        return;
      }
      const r = await fetch('/api/ask', {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(cell ? { question: q, cell: { lon: cell.lon, lat: cell.lat } } : { question: q }),
      });
      if (!r.ok) throw new Error((await r.json().catch(() => null))?.detail ?? `HTTP ${r.status}`);
      onResult((await r.json()) as AskResult);
    } catch (e) {
      setError(e instanceof Error ? e.message : String(e));
      if (backend.kind === 'browser' && !model.current?.loaded) {
        model.current = null;
        setBackend({ ...backend, state: 'off' });
      }
    } finally {
      setBusy(false);
      setStreamed('');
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
          <button type="submit" disabled={Boolean(busy) || question.trim().length < 3}>
            {busy ? 'Thinking…' : 'Ask'}
          </button>
          {result && (
            <button type="button" onClick={() => onResult(null)}>
              Clear
            </button>
          )}
          {backend.kind === 'browser' && !busy && (
            <button type="button" title="Free the GPU memory; the model stays stored in this browser" onClick={() => void unloadModel(false)}>
              Unload model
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
      {busy && backend.kind === 'server' && <p className="hint">A local model reads the map data; this takes about 20 s.</p>}
      {busy === 'plan' && backend.kind === 'browser' && <p className="hint">Reading the question to search the map data…</p>}
      {busy === 'answer' && (
        <div className="answer streaming">
          <p>{renderAnswer(streamed)}</p>
        </div>
      )}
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
