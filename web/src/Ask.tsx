import { useEffect, useRef, useState, type ReactNode, type SyntheticEvent } from 'react';
import { askInBrowser, type LocalModel, type SelectedCell } from './ask/browserAsk';
import { BrowserModel, checkSupport, type Support } from './ask/browserModel';
import { ChromeModel, chromeModelStatus, type ChromeStatus } from './ask/chromeModel';
import { ANSWER_SYSTEM, PLAN_SYSTEM } from './ask/engine';
import { CHROME_TERMS_URL, MODEL_BYTES, MODEL_TERMS_URL, modelCached, removeModel } from './ask/opfs';
import { BOREHOLE_STYLE, SITE_STYLE, type Borehole, type LegendEntry, type SiteFeature } from './data';
import type { GeologyIndex } from './geometry';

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
// The question server rejects longer questions.
const MAX_QUESTION = 500;
const CITATION = /\[(F|B|S|M|C)-([A-Za-z0-9_/]+)\]/g;

type Props = {
  legend: Map<number, LegendEntry>;
  boreholes: Borehole[];
  sites: SiteFeature[];
  result: AskResult | null;
  onResult: (result: AskResult | null) => void;
  onPick: (target: AskTarget) => void;
  /** The geology the map already loaded, to find the formation under a selected cell. */
  geology: GeologyIndex;
  /** Whether the favourability layer exists in this build (the server reports it in server mode). */
  favourability: boolean;
  /** The cell selected on the favourability layer, sent with the question. */
  cell: SelectedCell | null;
};

// Where questions go: the local Python server (development), or a model in this browser:
// Chrome's built-in Gemini Nano when Chrome has it, otherwise Gemma 4 E2B (an opt-in download).
type Engine = 'chrome' | 'gemma';
type Backend =
  | { kind: 'probing' }
  | { kind: 'server'; model: string; favourability: boolean }
  | {
      kind: 'browser';
      engine: Engine;
      state: 'off' | 'loading' | 'ready';
      /** Gemma: stored in this browser. Chrome: model already downloaded by Chrome. */
      cached: boolean;
      /** Download or load progress, 0 to 1. */
      progress: number;
      chrome: ChromeStatus;
      gemma: Support;
    }
  | { kind: 'unsupported'; reason: string };

const OPT_IN_KEY = 'ask-browser-model'; // 'on' once the visitor has loaded Gemma here
const GB = (bytes: number) => (bytes / 1e9).toFixed(1);
const message = (e: unknown) => (e instanceof Error ? e.message : String(e));

/**
 * Ask the map. With the local question server (/api, development) it asks that; otherwise it
 * uses Chrome's built-in model where Chrome has one, or offers to run Gemma 4 E2B in this
 * browser, a 3.7 GB download the visitor opts into.
 */
export default function Ask({ legend, boreholes, sites, result, onResult, onPick, geology, favourability: hasFavourability, cell }: Props) {
  const [backend, setBackend] = useState<Backend>({ kind: 'probing' });
  const [question, setQuestion] = useState('');
  const [busy, setBusy] = useState<false | 'plan' | 'answer'>(false);
  const [streamed, setStreamed] = useState('');
  const [error, setError] = useState<string | null>(null);
  const gemma = useRef<BrowserModel | null>(null);
  const chrome = useRef<ChromeModel | null>(null);
  const update = (patch: Partial<Extract<Backend, { kind: 'browser' }>>) =>
    setBackend((b) => (b.kind === 'browser' ? { ...b, ...patch } : b));

  useEffect(() => {
    let cancelled = false;
    const browser = async () => {
      const [chromeStatus, gemmaSupport] = await Promise.all([chromeModelStatus(), checkSupport()]);
      const cached = gemmaSupport.ok && (await modelCached());
      if (cancelled) return;
      const optedIn = cached && localStorage.getItem(OPT_IN_KEY) === 'on';
      const base = { kind: 'browser' as const, progress: 0, chrome: chromeStatus, gemma: gemmaSupport };
      if (chromeStatus === 'available') {
        // Nothing to download or opt into: the session starts with the first question.
        setBackend({ ...base, engine: 'chrome', state: 'ready', cached: true });
      } else if ((chromeStatus === 'downloadable' || chromeStatus === 'downloading') && !optedIn) {
        setBackend({ ...base, engine: 'chrome', state: 'off', cached: false });
      } else if (gemmaSupport.ok) {
        setBackend({ ...base, engine: 'gemma', state: 'off', cached });
        if (optedIn) void loadGemma();
      } else setBackend({ kind: 'unsupported', reason: gemmaSupport.reason });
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
      gemma.current?.dispose();
      gemma.current = null;
      chrome.current?.dispose();
      chrome.current = null;
    };
  }, []);

  const loadGemma = async () => {
    setError(null);
    update({ engine: 'gemma', state: 'loading', progress: 0 });
    const m = (gemma.current ??= new BrowserModel());
    try {
      await m.load((loaded) => update({ progress: loaded / MODEL_BYTES }));
      localStorage.setItem(OPT_IN_KEY, 'on');
      update({ state: 'ready', cached: true });
    } catch (e) {
      gemma.current = null;
      setError(`Could not load the model: ${message(e)}`);
      update({ state: 'off' });
    }
  };

  /** Chrome's model: a click starts Chrome's own download when it doesn't have the model yet. */
  const loadChrome = async () => {
    setError(null);
    update({ engine: 'chrome', state: 'loading', progress: 0 });
    const m = (chrome.current ??= new ChromeModel());
    try {
      await m.load([PLAN_SYSTEM, ANSWER_SYSTEM], (progress) => update({ progress }));
      update({ state: 'ready', cached: true });
    } catch (e) {
      chrome.current = null;
      setError(`Chrome's built-in model could not start: ${message(e)}`);
      update({ state: 'off' });
    }
  };

  /** After Chrome's model fails: offer Gemma, which runs in the page instead. */
  const useGemma = async () => {
    chrome.current?.dispose();
    chrome.current = null;
    setError(null);
    update({ engine: 'gemma', state: 'off', cached: await modelCached() });
  };

  const unloadModel = async (remove: boolean) => {
    if (backend.kind === 'browser' && backend.engine === 'chrome') {
      // Chrome keeps the model; this only frees the memory until the next question.
      chrome.current?.dispose();
      return;
    }
    gemma.current?.dispose();
    gemma.current = null;
    localStorage.removeItem(OPT_IN_KEY);
    if (remove) await removeModel();
    update({ state: 'off', cached: remove ? false : backend.kind === 'browser' && backend.cached });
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
    const pct = Math.min(100, backend.progress * 100);
    const isChrome = backend.engine === 'chrome';
    return (
      <section className="ask">
        <h2>Ask the map <span className="badge">experimental</span></h2>
        <p className="hint">
          Ask about the rocks, boreholes and mineral sites in plain language.{' '}
          {isChrome
            ? "A small language model built into Chrome (Google's Gemini Nano) runs on this computer: your questions stay here."
            : "A small language model (Google's Gemma 4 E2B) runs in this browser on your GPU: your questions stay on this computer."}{' '}
          It answers only from the map data, with links to what it cites, and takes {isChrome ? 'about 10' : 'about 20'} s a question.
        </p>
        {backend.state === 'off' ? (
          <>
            <p className="hint">
              {isChrome
                ? 'Chrome downloads its model once (a few GB) and shares it with other sites.'
                : backend.cached
                  ? 'The model is already stored in this browser.'
                  : `The first use downloads ${GB(MODEL_BYTES)} GB, kept in this browser for next time.`}{' '}
              It needs about 3 GB of free GPU memory.{' '}
              {isChrome ? (
                <>
                  Gemini Nano is Google's, under its{' '}
                  <a href={CHROME_TERMS_URL} target="_blank" rel="noreferrer">
                    generative AI use policy
                  </a>
                  .
                </>
              ) : (
                <>
                  Gemma 4 is Google's,{' '}
                  <a href={MODEL_TERMS_URL} target="_blank" rel="noreferrer">
                    under Apache-2.0
                  </a>
                  , downloaded from Hugging Face.
                </>
              )}
            </p>
            <div className="buttons">
              {isChrome ? (
                <>
                  <button type="button" className="primary" onClick={() => void loadChrome()}>
                    Use Chrome's built-in model
                  </button>
                  {backend.gemma.ok && (
                    <button type="button" onClick={() => void useGemma()}>
                      Use Gemma instead
                    </button>
                  )}
                </>
              ) : (
                <>
                  <button type="button" className="primary" onClick={() => void loadGemma()}>
                    {backend.cached ? 'Load the model' : `Download the model (${GB(MODEL_BYTES)} GB)`}
                  </button>
                  {backend.cached && (
                    <button type="button" onClick={() => void unloadModel(true)}>
                      Delete it
                    </button>
                  )}
                </>
              )}
            </div>
          </>
        ) : (
          <>
            <div className="progress" role="progressbar" aria-valuenow={Math.round(pct)} aria-valuemin={0} aria-valuemax={100}>
              <div style={{ width: `${backend.cached ? 100 : pct}%` }} />
            </div>
            <p className="hint">
              {isChrome
                ? backend.progress > 0 && backend.progress < 1
                  ? `Chrome is downloading its model: ${Math.round(pct)}%. You can keep using the map.`
                  : "Starting Chrome's model…"
                : backend.cached || backend.progress >= 0.99
                  ? 'Loading the model onto the GPU…'
                  : `Downloading ${GB(backend.progress * MODEL_BYTES)} of ${GB(MODEL_BYTES)} GB. You can keep using the map.`}
            </p>
          </>
        )}
        {error && <p className="error">{error}</p>}
      </section>
    );
  }

  const favourability = backend.kind === 'server' ? backend.favourability : hasFavourability;

  const ask = async (q: string) => {
    if (q.trim().length < 3 || busy) return;
    setQuestion(q);
    setBusy('plan');
    setStreamed('');
    setError(null);
    onResult(null);
    try {
      if (backend.kind === 'browser') {
        let local: LocalModel;
        if (backend.engine === 'chrome') local = { kind: 'chrome', model: (chrome.current ??= new ChromeModel()) };
        else if (gemma.current?.loaded) local = { kind: 'gemma', model: gemma.current };
        else throw new Error('The model is not loaded.');
        onResult(
          await askInBrowser(local, q.trim(), legend, boreholes, sites, geology, cell, (text) => {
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
      setError(message(e));
      if (backend.kind === 'browser' && backend.engine === 'gemma' && !gemma.current?.loaded) {
        gemma.current = null;
        update({ state: 'off' });
      }
    } finally {
      setBusy(false);
      setStreamed('');
    }
  };

  // From the form's submit and from Enter in the text box.
  const submit = (e: SyntheticEvent) => {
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
      if (!hole) return <span key={key} className="cite" title="This borehole is not in the loaded data">borehole {ref}</span>;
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
          maxLength={MAX_QUESTION}
          placeholder="Ask about the rocks, boreholes or mineral sites…"
          onChange={(e) => setQuestion(e.target.value)}
          onKeyDown={(e) => {
            // Not while an input method is composing (accents, CJK): Enter confirms the character there.
            if (e.key === 'Enter' && !e.shiftKey && !e.nativeEvent.isComposing) submit(e);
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
            <button
              type="button"
              title={
                backend.engine === 'chrome'
                  ? 'Free the GPU memory; the model starts again with the next question'
                  : 'Free the GPU memory; the model stays stored in this browser'
              }
              onClick={() => void unloadModel(false)}
            >
              Unload model
            </button>
          )}
        </div>
      </form>
      {!result && !busy && backend.kind === 'browser' && backend.engine === 'chrome' && (
        <p className="hint">
          Answered by Gemini Nano, the model built into Chrome, on this computer: your questions stay here. It answers only from the map data;
          check what it cites.
        </p>
      )}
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
      {error && backend.kind === 'browser' && backend.engine === 'chrome' && backend.gemma.ok && !busy && (
        <div className="buttons">
          <button type="button" onClick={() => void useGemma()}>
            Use Gemma 4 E2B instead (3.7 GB download)
          </button>
        </div>
      )}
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
