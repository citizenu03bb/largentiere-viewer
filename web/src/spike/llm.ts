// Spike: can Gemma 4 E2B run Ask the map's plan and answer steps in the browser?
// Measures download, load time, time to first token and tokens per second, and keeps the
// raw outputs in window.spike for grading against the Python rules.
import { AutoConfig, AutoTokenizer, Gemma4ForCausalLM, GemmaForCausalLM, Tensor, TextStreamer, env } from '@huggingface/transformers';
import prompts from './prompts.json';

const MODEL_ID = 'onnx-community/gemma-4-E2B-it-ONNX';
type Run = { question: string; step: 'plan' | 'answer'; start_ms: number; end_ms: number; prompt_tokens: number; output_tokens: number; first_token_s: number; total_s: number; tok_per_s: number; output: string };
const spike = { env: {} as Record<string, unknown>, load: {} as Record<string, unknown>, runs: [] as Run[] };
(window as unknown as { spike: typeof spike }).spike = spike;

// URL options, so a run needs no clicks: ?embed=webgpu&cache=lazyRelease&repeat=2&auto=answers&from=5
const params = new URLSearchParams(location.search);
// ONNX Runtime WebGPU buffer cache for storage buffers: bucket (default), simple, lazyRelease, disabled.
const CACHE_MODE = params.get('cache') ?? '';

const $ = (id: string) => document.getElementById(id)!;
const log = (s: string) => { $('log').textContent += s + '\n'; };
const status = (s: string) => { $('status').textContent = s; };

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
let model: any; // Gemma4ForCausalLM, or GemmaForCausalLM running only the decoder (?embed=js)
let dtype: 'q4' | 'q4f16' = 'q4';

// Embeddings in JS (?embed=js). The embed_tokens graph is two 4-bit lookups: each token id picks a
// row, (q - zero_point) * scale per block of 32, times a constant. On the GPU the two tables take
// 1.76 GB; here the page reads only the rows it needs from the cached file in OPFS.
// Offsets are those of embed_tokens_q4.onnx_data (from the graph's external-data entries).
const TABLES = {
  inputs_embeds: { dim: 1536, q: 0, s: 201326592, z: 251658240, mul: 39.25 },
  per_layer_inputs: { dim: 35 * 256, q: 257949696, s: 1432354816, z: 1725956096, mul: 16 },
};
type Table = (typeof TABLES)[keyof typeof TABLES];
let embedFile: File | undefined;
const rowCache = new Map<number, [Float32Array, Float32Array]>();

async function readRow(t: Table, id: number): Promise<Float32Array> {
  const blocks = t.dim / 32;
  const [q, s, z] = await Promise.all([
    embedFile!.slice(t.q + (id * t.dim) / 2, t.q + ((id + 1) * t.dim) / 2).arrayBuffer(),
    embedFile!.slice(t.s + id * blocks * 4, t.s + (id + 1) * blocks * 4).arrayBuffer(),
    embedFile!.slice(t.z + (id * blocks) / 2, t.z + ((id + 1) * blocks) / 2).arrayBuffer(),
  ]);
  const qb = new Uint8Array(q), sb = new Float32Array(s), zb = new Uint8Array(z);
  const out = new Float32Array(t.dim);
  for (let i = 0; i < t.dim; i++) {
    const b = i >> 5;
    const qv = (qb[i >> 1] >> ((i & 1) << 2)) & 15;
    const zv = (zb[b >> 1] >> ((b & 1) << 2)) & 15;
    out[i] = (qv - zv) * sb[b] * t.mul;
  }
  return out;
}

async function embedJs(inputIds: Tensor): Promise<{ inputs_embeds: Tensor; per_layer_inputs: Tensor }> {
  const ids = Array.from(inputIds.data as BigInt64Array, Number);
  await Promise.all([...new Set(ids)].filter((id) => !rowCache.has(id)).map(async (id) => {
    // Image and audio placeholder ids use row 0 of the per-layer table, as in the graph.
    const pleId = id === 258880 || id === 258881 ? 0 : id;
    rowCache.set(id, await Promise.all([readRow(TABLES.inputs_embeds, id), readRow(TABLES.per_layer_inputs, pleId)]));
  }));
  const n = ids.length, e = new Float32Array(n * 1536), p = new Float32Array(n * 35 * 256);
  ids.forEach((id, k) => { const [a, b] = rowCache.get(id)!; e.set(a, k * 1536); p.set(b, k * 35 * 256); });
  return { inputs_embeds: new Tensor('float32', e, [1, n, 1536]), per_layer_inputs: new Tensor('float32', p, [1, n, 35, 256]) };
}

// Cache API put() failed for the ~1.8 GB weight files ("Unexpected internal error"), so every
// visit re-downloaded 3.6 GB. This cache streams each file into the origin-private file system.
const opfsName = (req: RequestInfo | URL) => String(req instanceof Request ? req.url : req).replace(/[^a-z0-9._-]/gi, '_');
const opfsCache = {
  async match(req: RequestInfo | URL) {
    try {
      const dir = await navigator.storage.getDirectory();
      const file = await (await dir.getFileHandle(opfsName(req))).getFile();
      return new Response(file, { headers: { 'content-length': String(file.size) } });
    } catch {
      return undefined;
    }
  },
  async put(req: RequestInfo | URL, response: Response, progress?: (d: { progress: number; loaded: number; total: number }) => void) {
    const dir = await navigator.storage.getDirectory();
    const tmp = opfsName(req) + '.part';
    const writable = await (await dir.getFileHandle(tmp, { create: true })).createWritable();
    const total = Number(response.headers.get('content-length') ?? 0);
    let loaded = 0;
    const reader = response.body!.getReader();
    for (;;) {
      const { done, value } = await reader.read();
      if (done) break;
      await writable.write(value);
      loaded += value.length;
      progress?.({ progress: total ? (loaded / total) * 100 : 0, loaded, total });
    }
    await writable.close();
    // Rename once complete (move() is in Chromium, not yet in the TS DOM types).
    await ((await dir.getFileHandle(tmp)) as FileSystemFileHandle & { move(name: string): Promise<void> }).move(opfsName(req));
  },
};

async function checkEnv() {
  const adapter = 'gpu' in navigator ? await (navigator as any).gpu.requestAdapter() : null;
  const f16 = Boolean(adapter?.features.has('shader-f16'));
  dtype = f16 ? 'q4f16' : 'q4';
  const storage = await navigator.storage.estimate();
  spike.env = { webgpu: Boolean(adapter), f16, dtype, vendor: adapter?.info?.vendor, arch: adapter?.info?.architecture, quota_gb: (storage.quota ?? 0) / 1e9 };
  $('env').textContent = `WebGPU ${adapter ? 'yes' : 'NO'}; shader-f16 ${f16}; using ${dtype}; storage quota ${((storage.quota ?? 0) / 1e9).toFixed(1)} GB`;
}

async function load() {
  env.allowLocalModels = false;
  env.useBrowserCache = false;
  env.useCustomCache = true;
  env.customCache = opfsCache;
  const embedMode = params.get('embed') ?? ($('embed-device') as HTMLSelectElement).value; // wasm | webgpu | js
  const embedDevice = (embedMode === 'wasm' ? 'wasm' : 'webgpu') as 'wasm' | 'webgpu';
  const files: Record<string, { loaded: number; total: number }> = {};
  const t0 = performance.now();
  let firstByte = 0;
  const progress = (p: any) => {
    if (p.status === 'progress' && p.file) {
      if (!firstByte) firstByte = performance.now();
      files[p.file] = { loaded: p.loaded, total: p.total };
      const loaded = Object.values(files).reduce((a, f) => a + f.loaded, 0);
      const total = Object.values(files).reduce((a, f) => a + f.total, 0);
      status(`Downloading ${(loaded / 1e9).toFixed(2)} / ${(total / 1e9).toFixed(2)} GB (${((performance.now() - t0) / 1000).toFixed(0)} s)`);
    }
  };
  tokenizer = await AutoTokenizer.from_pretrained(MODEL_ID, { progress_callback: progress });
  const sessionOptions = CACHE_MODE ? { session_options: { executionProviders: [{ name: 'webgpu', storageBufferCacheMode: CACHE_MODE } as any] } } : {};
  if (embedMode === 'js') {
    if (dtype !== 'q4') throw new Error('JS embeddings know only the q4 file layout (TABLES offsets)');
    // Load only the decoder. Gemma 4's config names Gemma4ForConditionalGeneration, which makes
    // any *ForCausalLM class load embed_tokens too (and a released session keeps its GPU memory),
    // so the config is relabelled as a plain decoder-only model reading decoder_model_merged.
    const embedUrl = `https://huggingface.co/${MODEL_ID}/resolve/main/onnx/embed_tokens_${dtype}.onnx_data`;
    if (!(await opfsCache.match(embedUrl))) {
      const res = await fetch(embedUrl);
      await opfsCache.put(embedUrl, res, (d) => progress({ status: 'progress', file: `onnx/embed_tokens_${dtype}.onnx_data`, loaded: d.loaded, total: d.total }));
    }
    embedFile = await (await (await navigator.storage.getDirectory()).getFileHandle(opfsName(embedUrl))).getFile();
    files[`onnx/embed_tokens_${dtype}.onnx_data (JS lookup)`] = { loaded: embedFile.size, total: embedFile.size };
    const config: any = await AutoConfig.from_pretrained(MODEL_ID);
    config.architectures = ['GemmaForCausalLM'];
    model = await GemmaForCausalLM.from_pretrained(MODEL_ID, {
      config, model_file_name: 'decoder_model_merged', dtype, device: 'webgpu', progress_callback: progress, ...sessionOptions,
    } as any);
    const forward = model.forward.bind(model);
    model.forward = async (p: any) => (p.inputs_embeds ? forward(p) : forward({ ...p, ...(await embedJs(p.input_ids)) }));
  } else {
    model = await Gemma4ForCausalLM.from_pretrained(MODEL_ID, {
      dtype: { embed_tokens: dtype, decoder_model_merged: dtype },
      device: { embed_tokens: embedDevice, decoder_model_merged: 'webgpu' },
      progress_callback: progress,
      ...sessionOptions,
    });
  }
  const bytes = Object.values(files).reduce((a, f) => a + f.total, 0);
  spike.load = { embed_device: embedMode, cache_mode: CACHE_MODE || 'default', dtype, bytes, files, total_s: (performance.now() - t0) / 1000 };
  log(`Loaded ${dtype}, buffer cache ${CACHE_MODE || 'default'}, embeddings on ${embedMode}: ${(bytes / 1e9).toFixed(2)} GB in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  log(JSON.stringify(Object.fromEntries(Object.entries(files).map(([k, f]) => [k, (f.total / 1e6).toFixed(0) + ' MB']))));
  status('Model ready');
  ($('plans') as HTMLButtonElement).disabled = ($('answers') as HTMLButtonElement).disabled = false;
}

async function generate(system: string, user: string, maxNew: number): Promise<Omit<Run, 'question' | 'step' | 'start_ms' | 'end_ms'>> {
  const messages = [{ role: 'system', content: system }, { role: 'user', content: user }];
  const inputs = tokenizer.apply_chat_template(messages, { add_generation_prompt: true, return_dict: true }) as any;
  const promptTokens = inputs.input_ids.dims[1];
  let first = 0;
  const t0 = performance.now();
  const streamer = new TextStreamer(tokenizer, { skip_prompt: true, skip_special_tokens: true, callback_function: () => { if (!first) first = performance.now(); } });
  const out = (await model.generate({ ...inputs, max_new_tokens: maxNew, do_sample: false, streamer })) as any;
  const total = (performance.now() - t0) / 1000;
  const newIds = out.slice(null, [promptTokens, null]);
  const text = tokenizer.batch_decode(newIds, { skip_special_tokens: true })[0];
  const outputTokens = newIds.dims[1];
  const decodeS = total - (first - t0) / 1000;
  return { prompt_tokens: promptTokens, output_tokens: outputTokens, first_token_s: (first - t0) / 1000, total_s: total, tok_per_s: outputTokens / Math.max(decodeS, 1e-3), output: text };
}

async function runAll(step: 'plan' | 'answer') {
  const from = Number(params.get('from') ?? 1); // ?from=5 starts at question 5
  const repeat = Number(params.get('repeat') ?? 1); // ?repeat=2 goes through the questions twice
  for (let pass = 1; pass <= repeat; pass++)
  for (const [i, item] of prompts.items.entries()) {
    if (i + 1 < from || (step === 'answer' && !item.evidence)) continue;
    status(`${step} pass ${pass} ${i + 1}/${prompts.items.length}: ${item.question}`);
    const start = Date.now();
    // After a WebGPU out-of-memory error generate() never settles: give up after 2 minutes.
    const timeout = new Promise<never>((_, reject) => setTimeout(() => reject(new Error(`timeout at pass ${pass} question ${i + 1}`)), 120_000));
    const r = await Promise.race([
      step === 'plan'
        ? generate(prompts.plan_system, `Question: ${item.question}`, 300)
        : generate(prompts.answer_system, `Question: ${item.question}\n\nEvidence:\n${item.evidence}`, 300),
      timeout,
    ]);
    spike.runs.push({ question: item.question, step, start_ms: start, end_ms: Date.now(), ...r });
    log(`[${step}] ${item.question}\n  prompt ${r.prompt_tokens} tok, first token ${r.first_token_s.toFixed(1)} s, ${r.output_tokens} tok at ${r.tok_per_s.toFixed(1)} tok/s, total ${r.total_s.toFixed(1)} s\n  ${r.output.replace(/\s+/g, ' ').slice(0, 300)}`);
  }
  status(`${step}s done`);
}

$('load').onclick = () => load().catch((e) => { status('Load failed'); log(String(e?.stack ?? e)); });
$('plans').onclick = () => runAll('plan').catch((e) => log(String(e?.stack ?? e)));
$('answers').onclick = () => runAll('answer').catch((e) => log(String(e?.stack ?? e)));
const fail = (e: any) => { status('FAILED: ' + String(e?.message ?? e).slice(0, 200)); log(String(e?.stack ?? e)); (spike as any).failed = String(e); };
checkEnv().then(async () => {
  const auto = params.get('auto'); // plans | answers | both
  if (!auto) return;
  try {
    await load();
    if (auto === 'plans' || auto === 'both') await runAll('plan');
    if (auto === 'answers' || auto === 'both') await runAll('answer');
    (spike as any).done = true;
  } catch (e) { fail(e); }
});
