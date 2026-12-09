import { WebMercatorViewport } from '@deck.gl/core';
import { describe, expect, it } from 'vitest';
import type { Box } from './geometry';
import { fitBoxView, framePadding, type Layout } from './viewport';

// A phone's bottom sheet, and the desktop side panel (300 px wide at 12 px from the edge).
const phone = (width: number, height = 700): Layout => ({ width, height, panel: { left: 0, top: height * 0.58, right: width, bottom: height } });
const desktop = (width = 1280, height = 800): Layout => ({ width, height, panel: { left: 12, top: 12, right: 312, bottom: height - 12 } });
const BOX: Box = [4.25, 44.5, 4.34, 44.58]; // about the Largentière district
const POINT: Box = [4.3, 44.54, 4.3, 44.54];

describe('fitBoxView (audit H3)', () => {
  it('reproduces the crash: the old fixed 430 px of padding throws up to 430 px wide', () => {
    const old = (width: number) =>
      new WebMercatorViewport({ width, height: 800 }).fitBounds(
        [[4.24, 44.49], [4.35, 44.59]],
        { padding: { left: 390, right: 40, top: 40, bottom: 40 } },
      );
    for (const w of [375, 390, 420, 430]) expect(() => old(w)).toThrow();
  });

  it.each([320, 360, 375, 390, 420, 430, 431, 600, 768, 1024, 1280, 1920])('frames a box at %i px wide', (width) => {
    const layout = width < 640 ? phone(width) : desktop(width);
    for (const box of [BOX, POINT]) {
      const view = fitBoxView(box, layout);
      expect(Number.isFinite(view.zoom)).toBe(true);
      expect(view.zoom).toBeLessThanOrEqual(14);
      expect(Number.isFinite(view.longitude) && Number.isFinite(view.latitude)).toBe(true);
    }
  });

  it('frames a box even when the panel covers the whole screen (no layout to trust)', () => {
    const layout: Layout = { width: 375, height: 600, panel: { left: 12, top: 12, right: 363, bottom: 588 } };
    expect(Number.isFinite(fitBoxView(BOX, layout).zoom)).toBe(true);
  });

  it('survives zero-sized and unmeasured layouts', () => {
    expect(Number.isFinite(fitBoxView(BOX, { width: 0, height: 0, panel: null }).zoom)).toBe(true);
    expect(Number.isFinite(fitBoxView(BOX, { width: 375, height: 700, panel: null }).zoom)).toBe(true);
  });

  it('puts the box beside the panel on desktop and above the sheet on a phone', () => {
    const d = fitBoxView(BOX, desktop());
    const p = fitBoxView(BOX, phone(375));
    // The box's centre is 4.295 E: the camera sits east of it beside a left panel...
    expect(d.longitude).toBeLessThan(4.295);
    // ...and south of it under a bottom sheet (the box is lifted into the top part).
    expect(p.latitude).toBeLessThan(44.54);
  });
});

describe('framePadding', () => {
  const sizes = [
    [320, 480],
    [375, 667],
    [390, 844],
    [430, 932],
    [768, 1024],
    [1280, 800],
  ];
  it.each(sizes)('never lets the padding eat the viewport at %i x %i', (width, height) => {
    for (const layout of [phone(width, height), desktop(width, height), { width, height, panel: null }] as Layout[]) {
      const p = framePadding(layout);
      expect(p.left + p.right).toBeLessThan(width);
      expect(p.top + p.bottom).toBeLessThan(height);
      for (const v of Object.values(p)) expect(v).toBeGreaterThanOrEqual(0);
    }
  });
  it('pads the side panel on a wide screen and the sheet on a narrow one', () => {
    expect(framePadding(desktop())).toMatchObject({ left: 332, right: 40 });
    const p = framePadding(phone(375, 700));
    expect(p.bottom).toBeGreaterThan(200);
    expect(p.left).toBe(40);
  });
});
