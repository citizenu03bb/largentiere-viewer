// Python behaviours the evidence text depends on, so the TypeScript engine writes the same
// bytes as ask/src/geoviewer_ask/engine.py (checked against its fixtures in engine.test.ts).

const WORD = '[\\p{L}\\p{N}_]';
// Python's \b treats accented letters as word characters; JavaScript's does not, even with /u.
const BOUNDARY = `(?:(?<!${WORD})(?=${WORD})|(?<=${WORD})(?!${WORD}))`;

/** Compile a Python `re` pattern (the subset engine.py uses) as a JavaScript RegExp. */
export function pyRegex(source: string, ignoreCase: boolean, extraFlags = ''): RegExp {
  let out = '';
  for (let i = 0; i < source.length; i++) {
    if (source[i] === '\\' && source[i + 1] === 'b') {
      out += BOUNDARY;
      i++;
    } else if (source[i] === '\\') {
      out += source.slice(i, i + 2);
      i++;
    } else {
      out += source[i];
    }
  }
  return new RegExp(out, `u${ignoreCase ? 'i' : ''}${extraFlags}`);
}

/** Python `format(x, f".{digits}f")`: correct rounding, exact ties to even (toFixed rounds them up). */
export function pyFixed(x: number, digits: number): string {
  const exact = Math.abs(x).toFixed(digits + 60); // the double's exact decimal expansion
  const cut = exact.indexOf('.') + 1 + digits;
  if (/^50*$/.test(exact.slice(cut))) {
    const kept = exact.slice(0, cut).replace(/\.$/, '');
    if (Number(kept[kept.length - 1]) % 2 === 0) return (x < 0 ? '-' : '') + kept;
  }
  return x.toFixed(digits);
}

/** Python `str(x)` for a value that is a float in Python (JSON loses the difference: 3.0 -> 3). */
export const pyFloat = (x: number): string => (Number.isInteger(x) ? x.toFixed(1) : String(x));

/** Python `format(x, "g")` for the plain magnitudes used here (no exponent). */
export const pyG = (x: number): string => String(Number(x.toPrecision(6)));

/** Python `format(x, ".0%")`. */
export const pyPercent = (x: number): string => `${pyFixed(x * 100, 0)}%`;

/** Python truthiness of a JSON value. */
export function truthy(v: unknown): boolean {
  if (Array.isArray(v)) return v.length > 0;
  if (v && typeof v === 'object') return Object.keys(v).length > 0;
  return Boolean(v);
}

/** Python `s[:n]` (by code point). */
export const pySlice = (s: string, n: number): string => Array.from(s).slice(0, n).join('');

/** `collections.Counter(values).most_common(n)`: by count, ties in first-seen order. */
export function mostCommon<T>(values: T[], n: number): [T, number][] {
  const counts = new Map<T, number>();
  for (const v of values) counts.set(v, (counts.get(v) ?? 0) + 1);
  return [...counts.entries()].sort((a, b) => b[1] - a[1]).slice(0, n);
}

/** `list(dict.fromkeys(values))`. */
export const unique = <T,>(values: T[]): T[] => [...new Set(values)];
