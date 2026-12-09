import { useCallback, useEffect, useRef, useState } from 'react';

export type Fix = { lon: number; lat: number; accuracy: number; time: number };
export type GeoState =
  | { status: 'off' }
  | { status: 'asking' }
  | { status: 'on'; fix: Fix }
  | { status: 'error'; message: string };

const MESSAGES: Record<number, string> = {
  1: 'Location permission was refused. Allow it in the browser’s site settings to use this.',
  2: 'Your position could not be found.',
  3: 'Finding your position took too long. Try again outdoors or with GPS on.',
};

/**
 * Follows the device's position, only after `start()` (a click), so opening the map never
 * asks for permission. The position stays in this page: it is not stored or sent.
 */
export function useGeolocation() {
  const [state, setState] = useState<GeoState>({ status: 'off' });
  const watch = useRef<number | null>(null);
  const hasFix = useRef(false);

  const stop = useCallback(() => {
    if (watch.current !== null) navigator.geolocation.clearWatch(watch.current);
    watch.current = null;
    setState({ status: 'off' });
  }, []);

  const start = useCallback(() => {
    if (!('geolocation' in navigator) || !window.isSecureContext) {
      setState({ status: 'error', message: 'This browser cannot share its location with this page.' });
      return;
    }
    if (watch.current !== null) navigator.geolocation.clearWatch(watch.current);
    hasFix.current = false;
    setState({ status: 'asking' });
    watch.current = navigator.geolocation.watchPosition(
      (p) => {
        hasFix.current = true;
        setState({
          status: 'on',
          fix: { lon: p.coords.longitude, lat: p.coords.latitude, accuracy: p.coords.accuracy, time: p.timestamp },
        });
      },
      (e) => {
        // A timeout after a first fix only means no newer one yet: keep the last position.
        if (e.code === e.TIMEOUT && hasFix.current) return;
        if (watch.current !== null) navigator.geolocation.clearWatch(watch.current);
        watch.current = null;
        setState({ status: 'error', message: MESSAGES[e.code] ?? e.message });
      },
      { enableHighAccuracy: true, maximumAge: 10_000, timeout: 30_000 },
    );
  }, []);

  useEffect(() => () => {
    if (watch.current !== null) navigator.geolocation.clearWatch(watch.current);
  }, []);

  return { state, start, stop };
}
