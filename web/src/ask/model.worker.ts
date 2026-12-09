// Gemma 4 E2B in a Web Worker, on WebGPU, so loading and generating never block the map.
//
// Only the decoder runs on the GPU. The per-layer embeddings (1.76 GB of 4-bit tables) are read
// row by row from the cached file in OPFS: on the GPU they left a 6 GB card about 400 MB free,
// and long prompts ran out of memory (docs/spike-browser-llm.md).
import { AutoConfig, AutoTokenizer, GemmaForCausalLM, Tensor, TextStreamer, env } from '@huggingface/transformers';
import { EMBED_URL, EXPECTED, MODEL_ID, MODEL_REVISION, opfsCache, opfsName, removeStale } from './opfs';

export type WorkerIn = { type: 'load' } | { type: 'generate'; id: number; system: string; user: string; maxNew: number };
export type WorkerOut =
  | { type: 'progress'; loaded: number }
  | { type: 'ready'; seconds: number }
  | { type: 'token'; id: number; text: string }
  | { type: 'done'; id: number; text: string; promptTokens: number; outputTokens: number; seconds: number }
  | { type: 'error'; id?: number; message: string };

const post = (m: WorkerOut) => postMessage(m);

// embed_tokens is two lookups: each token id picks a row, (q - zero_point) * scale per block
// of 32, times a constant. Offsets are those of embed_tokens_q4.onnx_data at MODEL_REVISION,
// whose size and SHA-256 opfs.ts checks (the last table ends exactly at its 1,762,656,256 bytes).
const TABLES = {
  inputs_embeds: { dim: 1536, q: 0, s: 201326592, z: 251658240, mul: 39.25 },
  per_layer_inputs: { dim: 35 * 256, q: 257949696, s: 1432354816, z: 1725956096, mul: 16 },
};
type Table = (typeof TABLES)[keyof typeof TABLES];
let embedFile: File;
const rowCache = new Map<number, [Float32Array, Float32Array]>();

async function readRow(t: Table, id: number): Promise<Float32Array> {
  const blocks = t.dim / 32;
  const [q, s, z] = await Promise.all([
    embedFile.slice(t.q + (id * t.dim) / 2, t.q + ((id + 1) * t.dim) / 2).arrayBuffer(),
    embedFile.slice(t.s + id * blocks * 4, t.s + (id + 1) * blocks * 4).arrayBuffer(),
    embedFile.slice(t.z + (id * blocks) / 2, t.z + ((id + 1) * blocks) / 2).arrayBuffer(),
  ]);
  const qb = new Uint8Array(q);
  const sb = new Float32Array(s);
  const zb = new Uint8Array(z);
  const out = new Float32Array(t.dim);
  for (let i = 0; i < t.dim; i++) {
    const b = i >> 5;
    const qv = (qb[i >> 1] >> ((i & 1) << 2)) & 15;
    const zv = (zb[b >> 1] >> ((b & 1) << 2)) & 15;
    out[i] = (qv - zv) * sb[b] * t.mul;
  }
  return out;
}

async function embed(inputIds: Tensor): Promise<{ inputs_embeds: Tensor; per_layer_inputs: Tensor }> {
  const ids = Array.from(inputIds.data as BigInt64Array, Number);
  await Promise.all(
    [...new Set(ids)].filter((id) => !rowCache.has(id)).map(async (id) => {
      const pleId = id === 258880 || id === 258881 ? 0 : id; // image/audio placeholders use row 0, as in the graph
      rowCache.set(id, await Promise.all([readRow(TABLES.inputs_embeds, id), readRow(TABLES.per_layer_inputs, pleId)]));
    }),
  );
  const n = ids.length;
  const e = new Float32Array(n * 1536);
  const p = new Float32Array(n * 35 * 256);
  ids.forEach((id, k) => {
    const [a, b] = rowCache.get(id)!;
    e.set(a, k * 1536);
    p.set(b, k * 35 * 256);
  });
  return { inputs_embeds: new Tensor('float32', e, [1, n, 1536]), per_layer_inputs: new Tensor('float32', p, [1, n, 35, 256]) };
}

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
let model: any; // GemmaForCausalLM running Gemma 4's decoder

async function load() {
  const t0 = performance.now();
  env.allowLocalModels = false;
  env.useBrowserCache = false;
  env.useCustomCache = true;
  env.customCache = opfsCache;
  await removeStale().catch(() => undefined); // files from an earlier pinned (or unpinned) revision
  const revision = MODEL_REVISION;
  const files = new Map<string, number>();
  const report = () => post({ type: 'progress', loaded: [...files.values()].reduce((a, b) => a + b, 0) });
  const progress = (p: { status: string; file?: string; loaded?: number }) => {
    if (p.status === 'progress' && p.file) {
      files.set(p.file, p.loaded ?? 0);
      report();
    }
  };
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { revision, progress_callback: progress });
  if (!(await opfsCache.match(EMBED_URL))) {
    const res = await fetch(EMBED_URL);
    if (!res.ok) throw new Error(`Download failed: HTTP ${res.status}`);
    await opfsCache.put(EMBED_URL, res, (d) => {
      files.set('embed', d.loaded);
      report();
    });
  }
  embedFile = await (await (await navigator.storage.getDirectory()).getFileHandle(opfsName(EMBED_URL))).getFile();
  if (embedFile.size !== EXPECTED[EMBED_URL].size) throw new Error('The cached embedding file has the wrong size: remove the model and load it again');
  files.set('embed', embedFile.size);
  // Gemma 4's config names Gemma4ForConditionalGeneration, which makes any *ForCausalLM class
  // load embed_tokens onto the GPU too (and a released session keeps its memory): relabel it
  // as a plain decoder-only model reading decoder_model_merged.
  const config: any = await AutoConfig.from_pretrained(MODEL_ID, { revision });
  config.architectures = ['GemmaForCausalLM'];
  model = await GemmaForCausalLM.from_pretrained(MODEL_ID, {
    config, revision, model_file_name: 'decoder_model_merged', dtype: 'q4', device: 'webgpu', progress_callback: progress,
  } as any);
  const forward = model.forward.bind(model);
  model.forward = async (p: any) => (p.inputs_embeds ? forward(p) : forward({ ...p, ...(await embed(p.input_ids)) }));
  post({ type: 'ready', seconds: (performance.now() - t0) / 1000 });
}

async function generate(id: number, system: string, user: string, maxNew: number) {
  const t0 = performance.now();
  const messages = [{ role: 'system', content: system }, { role: 'user', content: user }];
  const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true }) as any;
  const promptTokens = inputs.input_ids.dims[1];
  const streamer = new TextStreamer(tokenizer, {
    skip_prompt: true, skip_special_tokens: true, callback_function: (text: string) => post({ type: 'token', id, text }),
  });
  const out = await model.generate({ ...inputs, max_new_tokens: maxNew, do_sample: false, streamer });
  const newIds = out.slice(null, [promptTokens, null]);
  const text = tokenizer.batch_decode(newIds, { skip_special_tokens: true })[0];
  post({ type: 'done', id, text, promptTokens, outputTokens: newIds.dims[1], seconds: (performance.now() - t0) / 1000 });
}

onmessage = (e: MessageEvent<WorkerIn>) => {
  const m = e.data;
  const fail = (err: unknown, id?: number) => post({ type: 'error', id, message: err instanceof Error ? err.message : String(err) });
  if (m.type === 'load') load().catch((err) => fail(err));
  else generate(m.id, m.system, m.user, m.maxNew).catch((err) => fail(err, m.id));
};
