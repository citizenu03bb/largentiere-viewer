// "Ask the map" in the browser: a port of ask/src/geoviewer_ask/engine.py.
//
// 1. Plan: the chat model turns the question into filters and a legend search phrase
//    (held to PLAN_SCHEMA where the runtime can, as Chrome's Prompt API does; otherwise the
//    schema is only in the prompt). Code rules fix the plan.
// 2. Evidence: this module runs the filters, searches the legend and counts the formations
//    that host the matching sites and boreholes.
// 3. Answer: the chat model answers from that evidence only, citing tags such as [F-123];
//    citations that are not in the evidence are removed.
//
// Prompts, value lists and patterns come from spec.json, written by the Python engine.
// engine.test.ts checks this port against the Python engine's own intermediate results.
import spec from './spec.json';
import { mostCommon, pyFixed, pyFloat, pyG, pyPercent, pyRegex, pySlice, truthy, unique } from './py';

export const PLAN_SYSTEM: string = spec.plan_system;
export const ANSWER_SYSTEM: string = spec.answer_system;
/** The plan's JSON schema, for runtimes that can hold a reply to it. */
export const PLAN_SCHEMA: object = spec.plan_schema;
const { purposes: PURPOSES, site_kinds: SITE_KINDS, substances: SUBSTANCES } = spec;
const LIMITS = spec.limits;
const DISTRICT = spec.district as [number, number, number, number];

type PatternName = keyof typeof spec.patterns;
const re = (name: PatternName, flags = '') => pyRegex(spec.patterns[name].source, spec.patterns[name].ignore_case, flags);
const MIN_DEPTH = re('MIN_DEPTH');
const MAX_DEPTH = re('MAX_DEPTH');
const EN_GROUPED = re('EN_GROUPED');
const CITATION = re('CITATION', 'g');
const GROUPED = re('GROUPED', 'g');
const ANNOTATED = re('ANNOTATED', 'g');
const BARE = re('BARE', 'g');
const FAVOURABILITY_WORDS = re('FAVOURABILITY_WORDS');
const WHOLE_DEPARTMENT = re('WHOLE_DEPARTMENT');
const DISTRICT_WORDS = re('DISTRICT_WORDS');
const WHOLE_WORDS = re('WHOLE_WORDS');
const KIND_WORDS = re('KIND_WORDS');
const PURPOSE_WORDS = re('PURPOSE_WORDS');
const MAP_WORDS = re('MAP_WORDS');
const SUBSTANCE_WORDS = re('SUBSTANCE_WORDS');
const BOREHOLE_WORDS = re('BOREHOLE_WORDS');
const SITE_WORDS = re('SITE_WORDS');
/** The substances a question names, by code: a substance filter keeps exactly these. */
const SUBSTANCE_NAMES = Object.entries(spec.substance_names).map(([code, source]) => [code, pyRegex(source, true)] as const);

export type Filter = Record<string, unknown> & { include: boolean };
export type Plan = {
  about_map: boolean;
  area: 'district' | 'ardeche';
  legend_query: string | null;
  boreholes: Filter;
  sites: Filter;
  favourability: boolean;
};

export type LegendRow = { notation: string | null; description: string };
export type HoleRecord = {
  id: string; reference: string; lon: number; lat: number; depth: number; nature: string; purpose: string;
  substances: string[]; place: string; commune: string; date: string; formation: number | null;
};
export type SiteRecord = { index: number; lon: number; lat: number; kind: string; description: string; substances: string[]; formation: number | null };
export type RankedFormation = { legend_code: number; km2: number; mean_score: number; share_top1: number; share_top3: number };
export type FavMeta = {
  weights: { host: number; contact: number; faults: number };
  contact_reach_m: number;
  fault_reach_m: number;
  test: { sites_on_trias: number; sites_in_trias_cells: number; within_trias_auc: number; within_trias_auc_ci90: [number, number] };
  formations?: Record<string, RankedFormation[]>;
};
/** A favourability cell, as favourability.cellAt gives it, plus where it is and the formation there. */
export type PickedCell = { lon: number; lat: number; trias: boolean; contact: number; faults: number; score: number; top: number; formation: number | null };

export type AskData = {
  legend: Map<number, LegendRow>;
  boreholes: HoleRecord[];
  sites: SiteRecord[];
  districtArea: Map<number, number>;
  districtBounds: Map<number, [number, number, number, number]>;
  fav: FavMeta | null;
  /** Legend codes best matching a query, best first. */
  search: (query: string, k: number) => number[];
};

export type AskResult = {
  question: string;
  answer: string;
  formations: number[];
  boreholes: string[];
  sites: number[];
  cited: Record<string, (number | string)[]>;
  bbox: [number, number, number, number] | null;
  filters: { boreholes: string | null; sites: string | null; area: string; favourability: boolean; cell: boolean };
  plan: Omit<Plan, 'about_map'>;
  notes: string[];
  model: string;
  timings: Record<string, number>;
};

// ---- plan ------------------------------------------------------------------------------

const isObject = (v: unknown): v is Record<string, unknown> => v !== null && typeof v === 'object' && !Array.isArray(v);

/** A filter from the plan, keeping only known values; anything malformed counts as not given. */
function cleanFilter(d: unknown, allowed: Record<string, string[]>): Filter {
  const o = isObject(d) ? d : {};
  const out: Filter = { include: truthy(o.include) };
  for (const [key, values] of Object.entries(allowed)) {
    const given = o[key];
    const kept = Array.isArray(given) ? unique(given.filter((v): v is string => typeof v === 'string' && values.includes(v))) : [];
    out[key] = kept.length === values.length ? [] : kept; // every value listed means "any"
  }
  for (const key of ['min_depth', 'max_depth']) {
    const v = o[key];
    if (typeof v === 'number' && Number.isFinite(v) && v >= 0) out[key] = v;
  }
  return out;
}

/** The first JSON object in a reply, which may wrap it in ``` fences or sentences with braces of their own. */
export function firstJsonObject(raw: string): Record<string, unknown> | null {
  for (let start = raw.indexOf('{'); start !== -1; start = raw.indexOf('{', start + 1)) {
    let depth = 0;
    let inString = false;
    let escaped = false;
    for (let i = start; i < raw.length; i++) {
      const ch = raw[i];
      if (inString) {
        if (escaped) escaped = false;
        else if (ch === '\\') escaped = true;
        else if (ch === '"') inString = false;
      } else if (ch === '"') inString = true;
      else if (ch === '{') depth++;
      else if (ch === '}' && --depth === 0) {
        try {
          const d: unknown = JSON.parse(raw.slice(start, i + 1));
          if (isObject(d)) return d;
        } catch {
          // not JSON: try the next opening brace
        }
        break;
      }
    }
  }
  return null;
}

/** Parse the model's plan; on malformed output fall back to a legend search. */
export function parsePlan(raw: string, question: string): Plan {
  const d = firstJsonObject(raw);
  if (!d) return { about_map: true, area: 'district', legend_query: question, boreholes: { include: false }, sites: { include: false }, favourability: false };
  return {
    about_map: 'about_map' in d ? truthy(d.about_map) : true,
    area: d.area === 'ardeche' ? 'ardeche' : 'district',
    legend_query: typeof d.legend_query === 'string' && d.legend_query ? d.legend_query : null,
    boreholes: cleanFilter(d.boreholes, { purposes: PURPOSES, substances: SUBSTANCES }),
    sites: cleanFilter(d.sites, { kinds: SITE_KINDS, substances: SUBSTANCES }),
    favourability: truthy(d.favourability),
  };
}

/** A number matched by the depth patterns, in metres: commas group thousands in 1,500 and mark decimals in 1500,5. */
function metres(text: string): number | null {
  const fullEnGrouped = EN_GROUPED.exec(text);
  const s = fullEnGrouped && fullEnGrouped[0] === text ? text.replace(/,/g, '') : text.replace(/\s/gu, '').replace(/,/g, '.');
  const n = Number(s);
  return Number.isFinite(n) ? n : null;
}

/** Set depth limits from explicit phrases in the question, overriding the model. */
export function applyDepthPhrases(plan: Plan, question: string): Plan {
  const lo = MIN_DEPTH.exec(question);
  const hi = MAX_DEPTH.exec(question);
  if (!lo && !hi) return plan;
  const f: Filter = { include: true };
  for (const [k, v] of Object.entries(plan.boreholes)) if (k !== 'min_depth' && k !== 'max_depth') f[k] = v;
  f.include = true;
  f.purposes ??= [];
  f.substances ??= [];
  const min = lo && metres(lo[1]);
  const max = hi && metres(hi[1]);
  if (min != null) f.min_depth = min;
  if (max != null) f.max_depth = max;
  return { ...plan, boreholes: f };
}

const nonEmpty = (v: unknown) => Array.isArray(v) && v.length > 0;
/** Included with no filter at all: every record. */
const unfiltered = (f: Filter) =>
  truthy(f.include) && !Object.entries(f).some(([k, v]) => k !== 'include' && v !== null && !(Array.isArray(v) && v.length === 0));

/** Fix plan fields that the question's own words settle. */
export function applyQuestionRules(plan: Plan, question: string): Plan {
  const p = { ...plan };
  if (MAP_WORDS.test(question) || truthy(p.sites.include) || truthy(p.boreholes.include)) p.about_map = true;
  const department = WHOLE_DEPARTMENT.test(question);
  const district = DISTRICT_WORDS.test(question);
  if (department && (!district || WHOLE_WORDS.test(question))) p.area = 'ardeche';
  else if (district) p.area = 'district';
  if (!KIND_WORDS.test(question) && nonEmpty(p.sites.kinds)) p.sites = { ...p.sites, kinds: [] };
  if (!SUBSTANCE_WORDS.test(question)) {
    if (nonEmpty(p.boreholes.substances)) p.boreholes = { ...p.boreholes, substances: [] };
    if (nonEmpty(p.sites.substances)) p.sites = { ...p.sites, substances: [] };
  }
  const named = SUBSTANCE_NAMES.filter(([, words]) => words.test(question)).map(([code]) => code);
  if (named.length) {
    if (nonEmpty(p.boreholes.substances)) p.boreholes = { ...p.boreholes, substances: named };
    if (nonEmpty(p.sites.substances)) p.sites = { ...p.sites, substances: named };
  }
  if (!PURPOSE_WORDS.test(question) && nonEmpty(p.boreholes.purposes)) p.boreholes = { ...p.boreholes, purposes: [] };
  if (unfiltered(p.boreholes) && !BOREHOLE_WORDS.test(question)) p.boreholes = { ...p.boreholes, include: false };
  if (unfiltered(p.sites) && !SITE_WORDS.test(question)) p.sites = { ...p.sites, include: false };
  return p;
}

/** The plan step's output after every code rule. */
export function finalPlan(raw: string, question: string): Plan {
  const plan = applyQuestionRules(applyDepthPhrases(parsePlan(raw, question), question), question);
  return FAVOURABILITY_WORDS.test(question) ? { ...plan, favourability: true, about_map: true } : plan;
}

// ---- evidence --------------------------------------------------------------------------

const list = (f: Filter, key: string) => (Array.isArray(f[key]) ? (f[key] as string[]) : []);

/**
 * A minimum above the maximum, as in "deeper than 1,500 m or shallower than 50 m", keeps the depths
 * outside that band: read as "and" it could never match anything.
 */
export function depthMatches(depth: number, f: Filter): boolean {
  const lo = typeof f.min_depth === 'number' ? f.min_depth : null;
  const hi = typeof f.max_depth === 'number' ? f.max_depth : null;
  if (lo != null && hi != null && lo > hi) return depth >= lo || depth <= hi;
  return (lo == null || depth >= lo) && (hi == null || depth <= hi);
}

export function filterBoreholes(holes: HoleRecord[], f: Filter): HoleRecord[] {
  if (!truthy(f.include)) return [];
  const purposes = list(f, 'purposes');
  const subs = list(f, 'substances');
  const out = holes.filter(
    (h) =>
      (!purposes.length || purposes.includes(h.purpose)) &&
      (!subs.length || subs.some((s) => h.substances.includes(s))) &&
      depthMatches(h.depth, f),
  );
  return out.sort((a, b) => b.depth - a.depth);
}

export function filterSites(sites: SiteRecord[], f: Filter): SiteRecord[] {
  if (!truthy(f.include)) return [];
  const kinds = list(f, 'kinds');
  const subs = list(f, 'substances');
  return sites.filter((s) => (!kinds.length || kinds.includes(s.kind)) && (!subs.length || subs.some((x) => s.substances.includes(x))));
}

export const inDistrict = (r: { lon: number; lat: number }) =>
  DISTRICT[0] <= r.lon && r.lon <= DISTRICT[2] && DISTRICT[1] <= r.lat && r.lat <= DISTRICT[3];

function describe(f: Filter): string {
  const parts = Object.entries(f)
    .filter(([k, v]) => k !== 'include' && v !== null && !(Array.isArray(v) && v.length === 0))
    .map(([k, v]) => `${k} ${Array.isArray(v) ? v.join('/') : typeof v === 'number' ? pyFloat(v) : String(v)}`);
  return parts.length ? parts.join(', ') : 'no filter (all)';
}

const on = (r: { formation: number | null }) => (r.formation != null ? `[F-${r.formation}]` : 'no mapped formation');

/** Distance recovered from a linear-decay membership, as the app's panel words it. */
export function distancePhrase(reachM: number, membership: number): string {
  if (membership <= 0) return `more than ${pyG(reachM / 1000)} km`;
  const km = ((1 - membership) * reachM) / 1000;
  return km < 0.1 ? 'less than 0.1 km' : `about ${pyFixed(km, 1)} km`;
}

function favourabilityLines(data: AskData, plan: Plan, cell: PickedCell | null): [string[], number[]] {
  const m = data.fav!;
  const { weights: w, test } = m;
  const lines = [
    'Favourability model (cite as [M-model]):',
    `[M-model] An expert-weighted ranking of 100 m map cells for Largentière-type lead-zinc: ` +
      `${pyFloat(w.host)} x on a Triassic formation + ${pyFloat(w.contact)} x nearness to the basement-cover contact ` +
      `(zero beyond ${pyG(m.contact_reach_m / 1000)} km) + ${pyFloat(w.faults)} x nearness to a mapped fault (zero beyond ` +
      `${pyG(m.fault_reach_m / 1000)} km), so scores run from 0 to 1. The weights were set by hand before testing. ` +
      `Test: among Triassic cells, the ${test.sites_in_trias_cells} known deposits rank above a random cell ` +
      `(AUC ${pyFloat(test.within_trias_auc)}, 90% interval ${pyFloat(test.within_trias_auc_ci90[0])}-${pyFloat(test.within_trias_auc_ci90[1])}); ` +
      'being on the Trias does most of the work. Caveat: BRGM (1977) puts the ore control on NW-SE faults, ' +
      'barely shown on the 1:50 000 map, so the fault layer mostly measures large NE-SW faults younger than the ore. ' +
      'BRGM also places the Largentière ore in the Middle-Upper Muschelkalk. It is a ranking, not a probability of ore.',
  ];
  const codes: number[] = [];
  const ranked = (m.formations?.[plan.area] ?? []).filter((r) => data.legend.has(r.legend_code)).slice(0, LIMITS.ranked_formations);
  if (ranked.length) {
    const where = plan.area === 'district' ? 'the district' : 'Ardèche';
    lines.push(`Formations ranking highest in ${where} (share of their area in the top 3% of the map; cite as [F-code]):`);
    for (const r of ranked) {
      const e = data.legend.get(r.legend_code)!;
      codes.push(r.legend_code);
      lines.push(
        `[F-${r.legend_code}] ${e.notation || ''}: ${pySlice(e.description, 200)} ` +
          `(${pyFloat(r.km2)} km²; mean score ${pyFixed(r.mean_score, 2)}; ${pyPercent(r.share_top3)} in the top 3%, ${pyPercent(r.share_top1)} in the top 1%)`,
      );
    }
  }
  const rankedCodes = [...codes];
  if (cell) {
    if (cell.formation != null) codes.push(cell.formation);
    const top = cell.top * 100;
    const t = cell.trias ? 1 : 0;
    lines.push('Selected cell (cite as [C-cell]):');
    lines.push(
      `[C-cell] The cell selected on the map: score ${pyFixed(cell.score, 2)} of 1, ` +
        `${top < 0.1 ? 'in the top 0.1%' : `in the top ${pyFixed(top, 1)}%`} of the map. ` +
        `Host: ${cell.trias ? 'on a Triassic formation' : 'not on the Trias'} (${pyFixed(w.host * t, 2)} of ${pyFloat(w.host)}). ` +
        `Basement-cover contact ${distancePhrase(m.contact_reach_m, cell.contact)} away (${pyFixed(w.contact * cell.contact, 2)} of ${pyFloat(w.contact)}). ` +
        `Nearest mapped fault ${distancePhrase(m.fault_reach_m, cell.faults)} away (${pyFixed(w.faults * cell.faults, 2)} of ${pyFloat(w.faults)}). ` +
        `Formation at the cell: ${cell.formation != null ? `[F-${cell.formation}]` : 'none mapped'}.`,
    );
    // A formation outside the ranked list still needs its legend text, or the model cannot name it.
    const e = cell.formation != null && !rankedCodes.includes(cell.formation) ? data.legend.get(cell.formation) : undefined;
    if (e) lines.push(`[F-${cell.formation}] ${e.notation || ''}: ${pySlice(e.description, 200)}`);
  }
  return [lines, codes];
}

export type Evidence = { text: string; formations: number[]; holes: HoleRecord[]; sites: SiteRecord[] };

/** Build the evidence text, with the formation codes, holes and sites it covers. */
export function gather(data: AskData, question: string, plan: Plan, cell: PickedCell | null = null): Evidence {
  const holes = filterBoreholes(data.boreholes, plan.boreholes);
  let sites = filterSites(data.sites, plan.sites);
  if (plan.area === 'district') sites = sites.filter(inDistrict);

  const hostValues = [...holes, ...sites].map((r) => r.formation).filter((c): c is number => c != null);
  const hosts = mostCommon(hostValues, LIMITS.host_formations).map(([c]) => c);
  const withFav = plan.favourability && data.fav != null;
  let retrieved: number[] = [];
  // the ranked formations replace the legend search when the question is only about favourability
  if (plan.legend_query || !(holes.length || sites.length || withFav)) {
    retrieved = data.search(`${question} ${plan.legend_query ?? ''}`.trim(), LIMITS.retrieved_formations);
  }
  let favLines: string[] = [];
  let favCodes: number[] = [];
  if (withFav) [favLines, favCodes] = favourabilityLines(data, plan, cell);
  let formations = unique([...hosts, ...retrieved]);

  const lines: string[] = [];
  if (formations.length) {
    lines.push('Formations (cite as [F-code]):');
    for (const code of formations) {
      const e = data.legend.get(code)!;
      const holeN = holes.filter((h) => h.formation === code).length;
      const siteN = sites.filter((s) => s.formation === code).length;
      const km2 = data.districtArea.get(code);
      const extra = [km2 === undefined ? 'not mapped in the district' : km2 >= 0.01 ? `${pyFloat(km2)} km² in the district` : '< 0.01 km² in the district'];
      if (siteN) extra.push(`${siteN} of the matched mineral sites lie on it`);
      if (holeN) extra.push(`${holeN} of the matched boreholes start (collar) on it`);
      lines.push(`[F-${code}] ${e.notation || ''}: ${pySlice(e.description, 400)} (${extra.join('; ')})`);
    }
  }
  if (truthy(plan.boreholes.include)) {
    lines.push('');
    lines.push(`Boreholes matching ${describe(plan.boreholes)}: ${holes.length} of ${data.boreholes.length} in the district.`);
    if (holes.length) {
      const depths = holes.map((h) => h.depth);
      lines.push(`Depth reached: ${pyFixed(Math.min(...depths), 0)} to ${pyFixed(Math.max(...depths), 0)} m. Deepest (cite as [B-id]):`);
      for (const h of holes.slice(0, LIMITS.examples)) {
        lines.push(
          `[B-${h.id}] ${h.reference}, ${h.nature.toLowerCase()}, ${pyFixed(h.depth, 0)} m, purpose ${h.purpose}` +
            `${h.substances.length ? ', ' + h.substances.join('/') : ''}, ${h.commune || h.place}` +
            `${h.date ? ', ' + pySlice(h.date, 4) : ''}, collar on ${on(h)}`,
        );
      }
    }
  }
  if (truthy(plan.sites.include)) {
    lines.push('');
    lines.push(
      `Mineral sites matching ${describe(plan.sites)}: ${sites.length} ${plan.area === 'district' ? 'in the district' : 'in Ardèche'}. Examples (cite as [S-index]):`,
    );
    for (const s of sites.slice(0, LIMITS.examples)) {
      lines.push(`[S-${s.index}] ${s.kind}, ${s.substances.join(',') || 'no substance given'}: ${s.description}, on ${on(s)}`);
    }
  }
  if (hostValues.length) {
    lines.push('');
    const siteHosts = mostCommon(sites.map((s) => s.formation).filter((c): c is number => c != null), LIMITS.host_formations);
    const holeHosts = mostCommon(holes.map((h) => h.formation).filter((c): c is number => c != null), LIMITS.host_formations);
    if (siteHosts.length) lines.push('Formations the matched mineral sites lie on, most frequent first: ' + siteHosts.map(([c, n]) => `[F-${c}] ${n}`).join(', '));
    if (holeHosts.length) {
      lines.push('Formations at the collars of the matched boreholes (surface rock, not the rock at depth): ' + holeHosts.map(([c, n]) => `[F-${c}] ${n}`).join(', '));
    }
  }
  if (favLines.length) {
    if (lines.length) lines.push('');
    lines.push(...favLines);
  }
  formations = unique([...formations, ...favCodes]);
  return { text: lines.join('\n'), formations, holes, sites };
}

// ---- answer ----------------------------------------------------------------------------

/** Keep only citations that point at evidence; drop the others from the text. */
export function validateCitations(
  text: string, formations: Set<number>, holes: Set<string>, sites: Set<number>, extra: Set<string> = new Set(),
): [string, Record<string, (number | string)[]>] {
  const cited: Record<string, (number | string)[]> = { F: [], B: [], S: [], M: [], C: [] };
  const digits = (s: string) => /^[0-9]+$/.test(s);
  const grouped = text
    .replace(GROUPED, (_m, inner: string) => inner.split(/[,;]/).map((t) => `[${t.trim()}]`).join(' '))
    .replace(ANNOTATED, '[$1]')
    .replace(BARE, '[$1]');
  const cleaned = grouped.replace(CITATION, (whole, kind: string, ref: string) => {
    const valid =
      (kind === 'F' && digits(ref) && formations.has(Number(ref))) ||
      (kind === 'B' && holes.has(ref)) ||
      (kind === 'S' && digits(ref) && sites.has(Number(ref))) ||
      ((kind === 'M' || kind === 'C') && extra.has(`${kind}-${ref}`));
    if (!valid) return '';
    const value = kind === 'F' || kind === 'S' ? Number(ref) : ref;
    if (!cited[kind].includes(value)) cited[kind].push(value);
    return whole;
  });
  return [tidyAfterRemoval(cleaned), cited];
}

/** Remove what dropping tags leaves behind: double spaces, space before punctuation, "()", ",." and the like. */
export function tidyAfterRemoval(text: string): string {
  return text
    .replace(/\[[FBSMC]-\]/g, '') // an empty tag, as in [B-]
    .replace(/[ \t]{2,}/g, ' ')
    .replace(/\([ \t]*\)/g, '')
    .replace(/[ \t]+([.,;:)])/g, '$1')
    .replace(/[,;:]+([.!?])/g, '$1')
    .replace(/([,;:])[,;:]+/g, '$1')
    .replace(/[ \t]{2,}/g, ' ')
    .trim();
}

function formationBounds(data: AskData, codes: number[]): [number, number, number, number] | null {
  const boxes = codes.map((c) => data.districtBounds.get(c)).filter((b) => b !== undefined);
  if (!boxes.length) return null;
  return [Math.min(...boxes.map((b) => b[0])), Math.min(...boxes.map((b) => b[1])), Math.max(...boxes.map((b) => b[2])), Math.max(...boxes.map((b) => b[3]))];
}

export function buildResult(
  data: AskData, question: string, plan: Plan, answer: string, cited: Record<string, (number | string)[]>,
  holes: HoleRecord[], sites: SiteRecord[], timings: Record<string, number>, model: string, cell: PickedCell | null = null,
): AskResult {
  const citedF = (cited.F ?? []) as number[];
  const points: [number, number][] = [...holes.map((h): [number, number] => [h.lon, h.lat]), ...sites.map((s): [number, number] => [s.lon, s.lat])];
  if (cell) points.push([cell.lon, cell.lat]);
  const bbox: AskResult['bbox'] = points.length
    ? [Math.min(...points.map((p) => p[0])), Math.min(...points.map((p) => p[1])), Math.max(...points.map((p) => p[0])), Math.max(...points.map((p) => p[1]))]
    : formationBounds(data, citedF);
  const fav = plan.favourability && data.fav != null;
  return {
    question,
    answer,
    formations: citedF,
    boreholes: holes.map((h) => h.id),
    sites: sites.map((s) => s.index),
    cited,
    bbox,
    filters: {
      boreholes: truthy(plan.boreholes.include) ? describe(plan.boreholes) : null,
      sites: truthy(plan.sites.include) ? describe(plan.sites) : null,
      area: plan.area,
      favourability: fav,
      cell: cell != null,
    },
    plan: { area: plan.area, legend_query: plan.legend_query, boreholes: plan.boreholes, sites: plan.sites, favourability: plan.favourability },
    notes: fav ? spec.favourability_notes : [],
    model,
    timings: Object.fromEntries(Object.entries(timings).map(([k, v]) => [k, Math.round(v * 10) / 10])),
  };
}

export type Chat = (system: string, user: string, step: 'plan' | 'answer') => Promise<string>;

/** Answer `question` with `chat`; `cell` is the cell selected on the favourability layer, if any. */
export async function ask(data: AskData, chat: Chat, model: string, question: string, cell: PickedCell | null = null): Promise<AskResult> {
  const t0 = performance.now();
  const plan = finalPlan(await chat(PLAN_SYSTEM, `Question: ${question}`, 'plan'), question);
  const planS = (performance.now() - t0) / 1000;
  if (!plan.about_map) {
    const answer = "This question is not about the map, so I can't answer it from the map data.";
    // a refusal carries no favourability notes
    return buildResult(data, question, { ...plan, favourability: false }, answer, {}, [], [], { plan_s: planS }, model);
  }
  const picked = data.fav && cell && plan.favourability ? cell : null;
  const ev = gather(data, question, plan, picked);
  const t1 = performance.now();
  const raw = await chat(ANSWER_SYSTEM, `Question: ${question}\n\nEvidence:\n${ev.text}`, 'answer');
  const timings = { plan_s: planS, answer_s: (performance.now() - t1) / 1000 };
  const extra = new Set<string>();
  if (data.fav && plan.favourability) extra.add('M-model');
  if (picked) extra.add('C-cell');
  const [answer, cited] = validateCitations(raw, new Set(ev.formations), new Set(ev.holes.map((h) => h.id)), new Set(ev.sites.map((s) => s.index)), extra);
  return buildResult(data, question, plan, answer, cited, ev.holes, ev.sites, timings, model, picked);
}
