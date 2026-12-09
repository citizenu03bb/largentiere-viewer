// Model files in the origin-private file system (OPFS). The Cache API refuses the ~1.8 GB weight
// files ("Unexpected internal error"), so Transformers.js gets this cache instead: each file is
// streamed to disk once and read from there on later visits.

export const MODEL_ID = 'onnx-community/gemma-4-E2B-it-ONNX';
export const MODEL_LABEL = 'Gemma 4 E2B (in this browser)';
export const MODEL_BYTES = 3.65e9; // tokenizer 19 MB, per-layer embeddings 1.76 GB, decoder 1.86 GB
const HF = `https://huggingface.co/${MODEL_ID}/resolve/main/`;
export const EMBED_URL = `${HF}onnx/embed_tokens_q4.onnx_data`;
export const DECODER_URL = `${HF}onnx/decoder_model_merged_q4.onnx_data`;
const OURS = /gemma-4-E2B-it-ONNX|ort-wasm/;

export const opfsName = (req: RequestInfo | URL) => String(req instanceof Request ? req.url : req).replace(/[^a-z0-9._-]/gi, '_');

type Progress = (d: { progress: number; loaded: number; total: number }) => void;

export const opfsCache = {
  async match(req: RequestInfo | URL): Promise<Response | undefined> {
    try {
      const dir = await navigator.storage.getDirectory();
      const file = await (await dir.getFileHandle(opfsName(req))).getFile();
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
    let loaded = 0;
    try {
      const reader = response.body!.getReader();
      for (;;) {
        const { done, value } = await reader.read();
        if (done) break;
        await writable.write(value);
        loaded += value.length;
        progress?.({ progress: total ? (loaded / total) * 100 : 0, loaded, total });
      }
      await writable.close();
    } catch (e) {
      // Release the file and drop the partial download; the next load starts it again.
      await writable.abort().catch(() => undefined);
      await dir.removeEntry(tmp).catch(() => undefined);
      throw e;
    }
    // Rename only once complete, so a broken download is never taken for a cached file.
    // (move() is in Chromium, not yet in the TS DOM types.)
    await ((await dir.getFileHandle(tmp)) as FileSystemFileHandle & { move(name: string): Promise<void> }).move(opfsName(req));
  },
};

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

/** Delete the model's files (and partial downloads) from this browser. */
export async function removeModel(): Promise<void> {
  const dir = await navigator.storage.getDirectory();
  for (const name of await names()) if (OURS.test(name)) await dir.removeEntry(name);
}
