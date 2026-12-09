// The keyword search against the Python engine's embedding search (fixtures.legend_searches).
import { existsSync, readFileSync } from 'node:fs';
import { describe, expect, it } from 'vitest';
import type { LegendEntry } from '../data';
import fixtures from './fixtures.json';
import { legendSearch } from './legendSearch';

const LEGEND = new URL('../../public/data/legend.json', import.meta.url);

describe.skipIf(!existsSync(LEGEND))('legend keyword search', () => {
  const rows = JSON.parse(readFileSync(LEGEND, 'utf8')) as LegendEntry[];
  const legend = new Map(rows.map((e) => [e.legend_code, e]));
  const search = legendSearch(legend);
  const show = (codes: number[]) => codes.map((c) => `${c} ${legend.get(c)?.notation ?? ''} ${legend.get(c)?.description.slice(0, 40)}`);

  it('finds formations the embedding search finds', () => {
    let overlap = 0;
    let firstHit = 0;
    const report: string[] = [];
    for (const [query, embedded] of fixtures.legend_searches as [string, number[]][]) {
      const found = search(query, 4);
      const shared = found.filter((c) => embedded.includes(c)).length;
      overlap += shared;
      if (found.includes(embedded[0])) firstHit++;
      report.push(`${shared}/4  ${query}\n   keywords:   ${show(found).join(' | ')}\n   embeddings: ${show(embedded).join(' | ')}`);
    }
    const n = fixtures.legend_searches.length;
    console.log(report.join('\n') + `\nshared ${overlap}/${n * 4}; embedding's first found in ${firstHit}/${n}`);
    expect(overlap).toBeGreaterThan(0);
  });

  it('reads English rock names through the glossary', () => {
    const codes = search('Where is the sandstone?', 4);
    expect(codes.length).toBeGreaterThan(0);
    for (const c of codes) expect(legend.get(c)!.description.toLowerCase()).toMatch(/grès|gréseu/);
  });
});
