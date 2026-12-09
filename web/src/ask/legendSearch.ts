// Keyword search over the legend (BM25), standing in for the Python engine's embedding search,
// so the browser needs no second model. The legend is French; questions are often English, so
// query words go through a small geology glossary first. legendSearch.test.ts compares it with
// the embedding search's results.
import type { LegendRow } from './engine';

const STOP = new Set(
  ('a au aux avec ce ces dans de des du en et la le les leur par pas plus pour sur un une ou est sont qui que quel quelle quels quelles ' +
    'trouve trouver on il y a d l s n the of and or in on at to for from with what which where why how are is be do does this that these ' +
    'those there any some map largentiere ardeche district rock rocks formation formations roche roches me show tell about near around').split(' '),
);

// English (or loose French) words -> legend vocabulary. Keys and values are folded forms.
const GLOSSARY: Record<string, string[]> = {
  sandstone: ['gres'], sandstones: ['gres'], conglomerate: ['conglomerat'], conglomerates: ['conglomerat'],
  limestone: ['calcaire'], limestones: ['calcaire'], dolomite: ['dolomie'], dolomites: ['dolomie'], marl: ['marne'], marls: ['marne'],
  clay: ['argile'], clays: ['argile'], shale: ['schiste'], schist: ['schiste'], schists: ['schiste', 'micaschiste'], slate: ['schiste'],
  granite: ['granite', 'granitique'], granites: ['granite'], gneiss: ['gneiss'], migmatite: ['migmatite'], migmatites: ['migmatite'],
  basalt: ['basalte'], basalts: ['basalte'], volcanic: ['volcanique', 'basalte'], volcaniques: ['volcanique', 'basalte', 'trachyte'],
  alluvium: ['alluvion'], alluvial: ['alluvion'], alluvions: ['alluvion'], scree: ['eboulis'], coal: ['charbon', 'houille'],
  quartzite: ['quartzite'], quartz: ['quartz'], vein: ['filon'], veins: ['filon'], gypsum: ['gypse'],
  triassic: ['trias'], jurassic: ['jurassique', 'lias'], cretaceous: ['cretace'], carboniferous: ['stephanien', 'houiller'],
  stephanian: ['stephanien'], keuper: ['keuper'], liassic: ['lias'], quaternary: ['quaternaire'],
  oldest: ['precambrien', 'cambrien', 'socle', 'gneiss'], basement: ['socle', 'gneiss', 'micaschiste'], sediment: ['sedimentaire'],
  sedimentary: ['sedimentaire'], metamorphic: ['metamorphique', 'gneiss', 'micaschiste'], lead: ['plomb'], zinc: ['zinc'],
  ore: ['mineralise', 'mineralisation'], mineralisation: ['mineralise'], mineralization: ['mineralise'], mineralised: ['mineralise'],
  // No legend text names an ore mineral: send them to the mineralised veins, as "ore" does.
  galena: ['mineralise', 'filon'], galene: ['mineralise', 'filon'], sphalerite: ['mineralise', 'filon'], blende: ['mineralise', 'filon'],
  baryte: ['mineralise', 'filon'], barite: ['mineralise', 'filon'], barytine: ['mineralise', 'filon'], fluorite: ['mineralise', 'filon'],
  fluorine: ['mineralise', 'filon'],
  // The legend says "Trias moyen", not Muschelkalk.
  muschelkalk: ['muschelkalk', 'trias', 'moyen'],
};

const fold = (s: string) => s.normalize('NFD').replace(/\p{M}/gu, '').toLowerCase().replace(/œ/g, 'oe');

/** Query word -> prefix: drop plural and common endings, so "dolomies" finds "dolomitiques". */
function stem(w: string): string {
  for (const end of ['iques', 'ique', 'euses', 'euse', 'eux', 'ees', 'ee', 'es', 's', 'x', 'e']) {
    if (w.length > end.length + 3 && w.endsWith(end)) return w.slice(0, -end.length);
  }
  return w;
}

const words = (text: string) => fold(text).split(/[^a-z0-9]+/).filter((w) => w.length >= 2 && !STOP.has(w));

function queryTerms(query: string): string[] {
  const out: string[] = [];
  for (const w of words(query)) {
    out.push(stem(w));
    if (GLOSSARY[w]) out.push(...GLOSSARY[w].map(stem));
  }
  return [...new Set(out)];
}

/**
 * BM25 where a query term matches every legend word it starts (terms of 4+ letters) or equals.
 * Ties go to the lower legend code.
 */
export function legendSearch(legend: Map<number, LegendRow>): (query: string, k: number) => number[] {
  const codes = [...legend.keys()].sort((a, b) => a - b);
  const docs = codes.map((c) => {
    const e = legend.get(c)!;
    const counts = new Map<string, number>();
    for (const w of words(`${e.notation ?? ''} ${e.description}`)) counts.set(w, (counts.get(w) ?? 0) + 1);
    return counts;
  });
  const lengths = docs.map((d) => [...d.values()].reduce((a, b) => a + b, 0));
  const avg = lengths.reduce((a, b) => a + b, 0) / lengths.length;
  const k1 = 1.2;
  const b = 0.75;
  return (query, k) => {
    const scores = new Array<number>(docs.length).fill(0);
    for (const term of queryTerms(query)) {
      const tfs = docs.map((d) => {
        let tf = 0;
        for (const [w, n] of d) if (w === term || (term.length >= 4 && w.startsWith(term))) tf += n;
        return tf;
      });
      const df = tfs.filter((tf) => tf > 0).length;
      if (!df) continue;
      const idf = Math.log(1 + (docs.length - df + 0.5) / (df + 0.5));
      tfs.forEach((tf, i) => {
        if (tf) scores[i] += (idf * tf * (k1 + 1)) / (tf + k1 * (1 - b + (b * lengths[i]) / avg));
      });
    }
    return scores
      .map((s, i) => [s, i] as const)
      .filter(([s]) => s > 0)
      .sort((x, y) => y[0] - x[0] || codes[x[1]] - codes[y[1]])
      .slice(0, k)
      .map(([, i]) => codes[i]);
  };
}
