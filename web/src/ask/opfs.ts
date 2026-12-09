// Model files in the origin-private file system (OPFS). The Cache API refuses the ~1.8 GB weight
// files ("Unexpected internal error"), so Transformers.js gets this cache instead: each file is
// streamed to disk once and read from there on later visits.
//
// The model is pinned to one commit of its Hugging Face repository: model.worker.ts reads the
// embedding tables at fixed byte offsets, which a new upload on `main` would silently break.
// The two weight files are checked against their published size and SHA-256 as they download.
import { sha256 } from '@noble/hashes/sha2.js';
import { bytesToHex } from '@noble/hashes/utils.js';

export const MODEL_ID = 'onnx-community/gemma-4-E2B-it-ONNX';
export const MODEL_REVISION = '6f21c99d7e18237f8d2ce92aadfdbfeba877f63a'; // `main` on 2026-10-13
export const MODEL_LABEL = 'Gemma 4 E2B (in this browser)';
export const MODEL_BYTES = 3.65e9; // tokenizer 19 MB, per-layer embeddings 1.76 GB, decoder 1.86 GB
export const MODEL_TERMS_URL = 'https://ai.google.dev/gemma/docs/gemma_4_license'; // Apache-2.0
// Chrome asks sites using its built-in model to follow this policy.
export const CHROME_TERMS_URL = 'https://policies.google.com/terms/generative-ai/use-policy';
const HF = `https://huggingface.co/${MODEL_ID}/resolve/${MODEL_REVISION}/`;
export const EMBED_URL = `${HF}onnx/embed_tokens_q4.onnx_data`;
export const DECODER_URL = `${HF}onnx/decoder_model_merged_q4.onnx_data`;
const OURS = /gemma-4-E2B-it-ONNX|ort-wasm/;

/** Size and SHA-256 of the big files at MODEL_REVISION (Hugging Face's LFS metadata). */
export const EXPECTED: Record<string, { size: number; sha256: string }> = {
  [EMBED_URL]: { size: 1762656256, sha256: '40fa957d9988b8a0160c8b0eb5c3f781a237627e9f7153f30514a4ffb2e62888' },
  [DECODER_URL]: { size: 1864102912, sha256: 'b879fe4b946c9b9ff6acb60f7c5eda3d2c9c4df8625895feb2d1e269002f0345' },
};

const urlOf = (req: RequestInfo | URL) => String(req instanceof Request ? req.url : req);

export const opfsName = (req: RequestInfo | URL) => urlOf(req).replace(/[^a-z0-9._-]/gi, '_');

type Progress = (d: { progress: number; loaded: number; total: number }) => void;

export const opfsCache = {
  async match(req: RequestInfo | URL): Promise<Response | undefined> {
    try {
      const dir = await navigator.storage.getDirectory();
      const file = await (await dir.getFileHandle(opfsName(req))).getFile();
      const expected = EXPECTED[urlOf(req)];
      if (expected && file.size !== expected.size) return undefined; // truncated or stale: download again
      return new Response(file, { headers: { 'content-length': String(file.size) } });
    } catch {
      return undefined;
    }
  },
  async put(req: RequestInfo | URL, response: Response, progress?: Progress): Promise<void> {
    const dir = await navigator.storage.getDirectory();
    const tmp = opfsName(req) + '.part';
    const writable = await (await dir.getFileHandle(tmp, { create: true })).createWritable();
    const total = Number(response.headers.get('content-length') ?? 0);
    const expected = EXPECTED[urlOf(req)];
    const hash = expected ? sha256.create() : null;
    let loaded = 0;
    try {
      const reader = response.body!.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        await writable.write(value);
        hash?.update(value);
        loaded += value.length;
        progress?.({ progress: total ? (loaded / total) * 100 : 0, loaded, total });
      }
      if (expected && hash) {
        const got = bytesToHex(hash.digest());
        if (loaded !== expected.size || got !== expected.sha256) {
          throw new Error(`Downloaded ${urlOf(req).split('/').pop()} does not match its checksum (${loaded} bytes, sha256 ${got.slice(0, 12)}…)`);
        }
      }
      await writable.close();
    } catch (e) {
      // Release the file and drop the partial download; the next load starts it again.
      await writable.abort().catch(() => undefined);
      await dir.removeEntry(tmp).catch(() => undefined);
      throw e;
    }
    // Rename only once complete, so a broken download is never taken for a cached file.
    await rename(dir, tmp, opfsName(req));
  },
};

/** Rename a file: move() where the browser has it (Chromium; not yet in the TS DOM types),
 *  otherwise copy it under the new name and delete the old one. */
export async function rename(dir: FileSystemDirectoryHandle, from: string, to: string): Promise<void> {
  const handle = (await dir.getFileHandle(from)) as FileSystemFileHandle & { move?(name: string): Promise<void> };
  if (typeof handle.move === 'function') {
    await handle.move(to);
    return;
  }
  const writable = await (await dir.getFileHandle(to, { create: true })).createWritable();
  try {
    await writable.write(await handle.getFile());
    await writable.close();
  } catch (e) {
    await writable.abort().catch(() => undefined);
    await dir.removeEntry(to).catch(() => undefined);
    throw e;
  }
  await dir.removeEntry(from);
}

async function names(): Promise<string[]> {
  const dir = await navigator.storage.getDirectory();
  const out: string[] = [];
  for await (const name of (dir as unknown as { keys(): AsyncIterable<string> }).keys()) out.push(name);
  return out;
}

/** True when both big weight files are on disk, so loading needs no download. */
export async function modelCached(): Promise<boolean> {
  try {
    const have = new Set(await names());
    return have.has(opfsName(EMBED_URL)) && have.has(opfsName(DECODER_URL));
  } catch {
    return false;
  }
}

/** Delete model files cached from another revision (they are never read again). */
export async function removeStale(): Promise<void> {
  const dir = await navigator.storage.getDirectory();
  const current = opfsName(HF);
  for (const name of await names()) {
    if (/gemma-4-E2B-it-ONNX/.test(name) && !name.startsWith(current)) await dir.removeEntry(name).catch(() => undefined);
  }
}

/** Delete the model's files (and partial downloads) from this browser. */
export async function removeModel(): Promise<void> {
  const dir = await navigator.storage.getDirectory();
  for (const name of await names()) if (OURS.test(name)) await dir.removeEntry(name);
}
