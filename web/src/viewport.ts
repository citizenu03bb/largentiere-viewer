// Camera helpers: tilt per mode, fly-to transitions, and framing a bounding box next to the side
// panel (or above the bottom sheet on a phone).
import { FlyToInterpolator, WebMercatorViewport, type MapViewState } from '@deck.gl/core';
import type { Box } from './geometry';

export type Mode = '2d' | '3d';

const PITCH_3D = 60;
const BEARING_3D = -25;

export const tilt = (mode: Mode) =>
  mode === '3d' ? { pitch: PITCH_3D, bearing: BEARING_3D, maxPitch: 85 } : { pitch: 0, bearing: 0, maxPitch: 60 };

/** A fly-to transition to `target`, keeping the mode's tilt. */
export const flyTarget = (target: MapViewState, mode: Mode): MapViewState => ({
  ...target,
  ...tilt(mode),
  transitionDuration: 1500,
  transitionInterpolator: new FlyToInterpolator(),
});

export type Padding = { left: number; right: number; top: number; bottom: number };
/** The window and the rectangle (client pixels) that the panel covers, if any. */
export type Layout = { width: number; height: number; panel: { left: number; top: number; right: number; bottom: number } | null };

const MARGIN = 40;
// What stays of the viewport on each axis, however much the panel covers.
const MIN_FRAME = 120;
const MAX_ZOOM = 14;

/**
 * Space to keep clear around a framed box, from the real layout: beside the panel when the map
 * is wider than it, above it when the panel is a bottom sheet (narrow screens). Never more than
 * the viewport leaves room for: fitBounds throws when the padding eats the whole viewport.
 */
export function framePadding({ width, height, panel }: Layout): Padding {
  const pad: Padding = { left: MARGIN, right: MARGIN, top: MARGIN, bottom: MARGIN };
  if (panel) {
    const bottomSheet = panel.top > height / 2 && panel.left <= width * 0.1 && panel.right >= width * 0.9;
    if (bottomSheet) pad.bottom = Math.max(height - panel.top, 0) + MARGIN / 2;
    else pad.left = Math.max(panel.right, 0) + MARGIN / 2;
  }
  // Scale an axis down if its padding would leave less than MIN_FRAME of the viewport.
  const fit = (a: number, b: number, size: number): [number, number] => {
    const room = Math.max(size - MIN_FRAME, 0);
    const sum = a + b;
    return sum <= room ? [a, b] : [(a * room) / sum, (b * room) / sum];
  };
  [pad.left, pad.right] = fit(pad.left, pad.right, width);
  [pad.top, pad.bottom] = fit(pad.top, pad.bottom, height);
  return pad;
}

/** Camera that frames a box in the layout, or a sensible one if the viewport cannot frame it. */
export function fitBoxView(box: Box, layout: Layout): Pick<MapViewState, 'longitude' | 'latitude' | 'zoom'> {
  const [minLon, minLat, maxLon, maxLat] = box;
  const d = 0.01; // degrees, so a single point still gets a frame
  const bounds: [[number, number], [number, number]] = [
    [minLon - d, minLat - d],
    [maxLon + d, maxLat + d],
  ];
  const viewport = new WebMercatorViewport({ width: Math.max(layout.width, 1), height: Math.max(layout.height, 1) });
  for (const padding of [framePadding(layout), undefined]) {
    try {
      const fit = viewport.fitBounds(bounds, padding && { padding });
      if (Number.isFinite(fit.zoom)) return { longitude: fit.longitude, latitude: fit.latitude, zoom: Math.min(fit.zoom, MAX_ZOOM) };
    } catch {
      // Last resort: try again without padding, then fall back to centring.
    }
  }
  return { longitude: (minLon + maxLon) / 2, latitude: (minLat + maxLat) / 2, zoom: 10 };
}

/** The window and the panel's rectangle as they are now. */
export function currentLayout(panel: HTMLElement | null): Layout {
  const r = panel?.getBoundingClientRect();
  return { width: window.innerWidth, height: window.innerHeight, panel: r ? { left: r.left, top: r.top, right: r.right, bottom: r.bottom } : null };
}
