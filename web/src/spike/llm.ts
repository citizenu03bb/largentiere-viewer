// Spike: can Gemma 4 E2B run Ask the map's plan and answer steps in the browser?
// Measures download, load time, time to first token and tokens per second, and keeps the
// raw outputs in window.spike for grading against the Python rules.
import { AutoTokenizer, Gemma4ForCausalLM, TextStreamer, env } from '@huggingface/transformers';
import prompts from './prompts.json';

const MODEL_ID = 'onnx-community/gemma-4-E2B-it-ONNX';
type Run = { question: string; step: 'plan' | 'answer'; prompt_tokens: number; output_tokens: number; first_token_s: number; total_s: number; tok_per_s: number; output: string };
const spike = { env: {} as Record<string, unknown>, load: {} as Record<string, unknown>, runs: [] as Run[] };
(window as unknown as { spike: typeof spike }).spike = spike;

const $ = (id: string) => document.getElementById(id)!;
const log = (s: string) => { $('log').textContent += s + '\n'; };
const status = (s: string) => { $('status').textContent = s; };

let tokenizer: Awaited<ReturnType<typeof AutoTokenizer.from_pretrained>>;
let model: Awaited<ReturnType<typeof Gemma4ForCausalLM.from_pretrained>>;
let dtype: 'q4' | 'q4f16' = 'q4';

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
  const embedDevice = ($('embed-device') as HTMLSelectElement).value as 'wasm' | 'webgpu';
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
  model = await Gemma4ForCausalLM.from_pretrained(MODEL_ID, {
    dtype: { embed_tokens: dtype, decoder_model_merged: dtype },
    device: { embed_tokens: embedDevice, decoder_model_merged: 'webgpu' },
    progress_callback: progress,
  });
  const bytes = Object.values(files).reduce((a, f) => a + f.total, 0);
  spike.load = { embed_device: embedDevice, dtype, bytes, files, total_s: (performance.now() - t0) / 1000 };
  log(`Loaded ${dtype}, embeddings on ${embedDevice}: ${(bytes / 1e9).toFixed(2)} GB in ${((performance.now() - t0) / 1000).toFixed(1)} s`);
  log(JSON.stringify(Object.fromEntries(Object.entries(files).map(([k, f]) => [k, (f.total / 1e6).toFixed(0) + ' MB']))));
  status('Model ready');
  ($('plans') as HTMLButtonElement).disabled = ($('answers') as HTMLButtonElement).disabled = false;
}

async function generate(system: string, user: string, maxNew: number): Promise<Omit<Run, 'question' | 'step'>> {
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
  const from = Number(new URLSearchParams(location.search).get('from') ?? 1); // ?from=5 starts at question 5
  for (const [i, item] of prompts.items.entries()) {
    if (i + 1 < from || (step === 'answer' && !item.evidence)) continue;
    status(`${step} ${i + 1}/${prompts.items.length}: ${item.question}`);
    const r = step === 'plan'
      ? await generate(prompts.plan_system, `Question: ${item.question}`, 300)
      : await generate(prompts.answer_system, `Question: ${item.question}\n\nEvidence:\n${item.evidence}`, 300);
    spike.runs.push({ question: item.question, step, ...r });
    log(`[${step}] ${item.question}\n  prompt ${r.prompt_tokens} tok, first token ${r.first_token_s.toFixed(1)} s, ${r.output_tokens} tok at ${r.tok_per_s.toFixed(1)} tok/s, total ${r.total_s.toFixed(1)} s\n  ${r.output.replace(/\s+/g, ' ').slice(0, 300)}`);
  }
  status(`${step}s done`);
}

$('load').onclick = () => load().catch((e) => { status('Load failed'); log(String(e?.stack ?? e)); });
$('plans').onclick = () => runAll('plan').catch((e) => log(String(e?.stack ?? e)));
$('answers').onclick = () => runAll('answer').catch((e) => log(String(e?.stack ?? e)));
checkEnv();
