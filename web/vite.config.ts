import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

export default defineConfig({
  plugins: [react()],
  // MapLibre resolves its worker file relative to its own module URL; pre-bundling
  // moves the library into .vite/deps without the worker, so serve it unbundled.
  optimizeDeps: { exclude: ['maplibre-gl'] },
  // The optional question server (ask/) runs on localhost:8791.
  server: { host: '127.0.0.1', port: 5173, proxy: { '/api': 'http://127.0.0.1:8791' } },
  preview: { proxy: { '/api': 'http://127.0.0.1:8791' } },
});
