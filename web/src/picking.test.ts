import { describe, expect, it } from 'vitest';
import { chipMode, isGroundClick } from './picking';
import type { Selection } from './SelectionPanel';

describe('isGroundClick (audit M1)', () => {
  it('counts the geology, and the terrain when the geology is hidden in 3D', () => {
    expect(isGroundClick('geology', true)).toBe(true);
    expect(isGroundClick('terrain', true)).toBe(true);
  });
  it('counts empty space', () => {
    expect(isGroundClick(undefined, false)).toBe(true);
    expect(isGroundClick('sites', false)).toBe(true);
  });
  it('lets sites, faults, veins and boreholes take precedence', () => {
    for (const id of ['sites', 'faults', 'veins', 'boreholes-collars', 'boreholes-traces']) expect(isGroundClick(id, true)).toBe(false);
  });
});

describe('chipMode (audit M9.7)', () => {
  const cell = { type: 'cell', lon: 4.3, lat: 44.5, cell: {} } as Selection;
  it('shows a chip beside a selected cell instead of replacing it', () => {
    expect(chipMode(cell)).toBe('peek');
  });
  it('replaces any other selection', () => {
    expect(chipMode(null)).toBe('replace');
    expect(chipMode({ type: 'fault', fault: { kind: 'fault', certainty: 'observed', description: '' } })).toBe('replace');
  });
});
