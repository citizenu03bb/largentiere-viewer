import { StrictMode } from 'react';
import { createRoot } from 'react-dom/client';
import 'maplibre-gl/dist/maplibre-gl.css';
import { setWorkerUrl } from 'maplibre-gl';
import workerUrl from 'maplibre-gl/dist/maplibre-gl-worker.mjs?worker&url';

// MapLibre builds its worker URL from a template string the bundler cannot see,
// so production builds ship the worker as a Vite worker chunk. In dev, the
// unbundled library (optimizeDeps.exclude) finds its worker on its own.
if (import.meta.env.PROD) setWorkerUrl(workerUrl);
import './styles.css';
import App from './App';

createRoot(document.getElementById('root')!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
