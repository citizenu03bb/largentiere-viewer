// Main-thread side of model.worker.ts: load once, then chat; a stuck generation restarts the worker.
import type { WorkerIn, WorkerOut } from './model.worker';

// After a WebGPU out-of-memory error, generate() never settles: give up and restart.
const TIMEOUT_MS = 120_000;

export type Support = { ok: true } | { ok: false; reason: string };

/** Can this browser run the model? WebGPU, and room for 3.7 GB of files. */
export async function checkSupport(): Promise<Support> {
  const gpu = (navigator as Navigator & { gpu?: { requestAdapter(): Promise<unknown> } }).gpu;
  if (!gpu) return { ok: false, reason: 'This browser has no WebGPU (try a recent Chrome or Edge).' };
  if (!(await gpu.requestAdapter().catch(() => null))) return { ok: false, reason: 'WebGPU found no usable GPU.' };
  if (!navigator.storage?.getDirectory) return { ok: false, reason: 'This browser cannot store the model files.' };
  const { quota = 0 } = await navigator.storage.estimate();
  if (quota < 4.2e9) return { ok: false, reason: `This browser allows ${(quota / 1e9).toFixed(1)} GB of storage here; the model needs 3.7 GB.` };
  return { ok: true };
}

type Pending = { resolve: (text: string) => void; reject: (e: Error) => void; onToken?: (t: string) => void; timer: number };

export class BrowserModel {
  private worker: Worker | null = null;
  private loading: Promise<number> | null = null;
  private pending = new Map<number, Pending>();
  private nextId = 1;

  /** Download (first time) and load the model; resolves with the load time in seconds. */
  load(onProgress: (loadedBytes: number) => void): Promise<number> {
    if (this.loading) return this.loading;
    const worker = new Worker(new URL('./model.worker.ts', import.meta.url), { type: 'module' });
    this.worker = worker;
    this.loading = new Promise<number>((resolve, reject) => {
      worker.onmessage = (e: MessageEvent<WorkerOut>) => {
        const m = e.data;
        if (m.type === 'progress') onProgress(m.loaded);
        else if (m.type === 'ready') resolve(m.seconds);
        else if (m.type === 'error' && m.id === undefined) reject(new Error(m.message));
        else this.onGeneration(m);
      };
      worker.onerror = (e) => reject(new Error(e.message || 'The model worker failed to start.'));
    });
    this.loading.catch(() => this.dispose());
    worker.postMessage({ type: 'load' } satisfies WorkerIn);
    return this.loading;
  }

  private onGeneration(m: WorkerOut) {
    if (!('id' in m) || m.id === undefined) return;
    const p = this.pending.get(m.id);
    if (!p) return;
    if (m.type === 'token') return p.onToken?.(m.text);
    clearTimeout(p.timer);
    this.pending.delete(m.id);
    if (m.type === 'done') p.resolve(m.text);
    else if (m.type === 'error') {
      p.reject(new Error(`The model failed: ${m.message}`));
      this.dispose(); // the GPU device is usually lost after an error
    }
  }

  async chat(system: string, user: string, maxNew: number, onToken?: (text: string) => void): Promise<string> {
    if (!this.worker || !this.loading) throw new Error('The model is not loaded.');
    await this.loading;
    const id = this.nextId++;
    return new Promise<string>((resolve, reject) => {
      const timer = window.setTimeout(() => {
        this.pending.delete(id);
        reject(new Error('The model stopped responding (likely out of GPU memory). Load it again to retry.'));
        this.dispose();
      }, TIMEOUT_MS);
      this.pending.set(id, { resolve, reject, onToken, timer });
      this.worker!.postMessage({ type: 'generate', id, system, user, maxNew } satisfies WorkerIn);
    });
  }

  get loaded(): boolean {
    return this.worker !== null;
  }

  dispose() {
    this.worker?.terminate();
    this.worker = null;
    this.loading = null;
    for (const p of this.pending.values()) {
      clearTimeout(p.timer);
      p.reject(new Error('The model was unloaded.'));
    }
    this.pending.clear();
  }
}
