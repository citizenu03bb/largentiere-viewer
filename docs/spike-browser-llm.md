# Spike: Ask the map with Gemma 4 E2B in the browser

Question: can the live map offer "Ask the map" as an opt-in, with the model
running in the visitor's browser (WebGPU), no server and no API key?

Date: 2026-12-09. Branch `spike/browser-llm`. Page: `web/spike.html`
(`npm run dev`, then `/spike.html`). URL options run it without clicks:
`?embed=js&auto=both&repeat=2` (embeddings `js`, `webgpu` or `wasm`;
`auto` = `plans`, `answers` or `both`; `from=N` starts at question N;
`cache=` sets ONNX Runtime's WebGPU buffer cache mode).

## Setup

- Machine: GeForce GTX 1660 Ti, 6 GB (Turing), Linux; Chromium 156 (the
  Claude desktop app's browser pane). WebGPU available, **no `shader-f16`**.
- Model: `onnx-community/gemma-4-E2B-it-ONNX` with Transformers.js 4.3.2,
  `Gemma4ForCausalLM` (text only: embeddings and decoder, no vision or audio
  encoder). Without f16 the page uses the `q4` build; GPUs with f16 would
  use `q4f16`, 3.1 GB instead of 3.65 GB (not tested here).
- Prompts: the same plan and answer prompts as the Python engine, the plan
  schema pasted into the prompt (no constrained decoding), and for answers
  the evidence the Python engine built from Ollama E2B's plan
  (`ask/scripts/dump_spike_prompts.py` → `web/src/spike/prompts.json`).

## Measurements

| What | Result |
|---|---|
| Download | 3.65 GB (decoder 1.86 GB, per-layer embeddings 1.76 GB, tokenizer 19 MB) in 366–369 s here, about 10 MB/s |
| Browser Cache API | **Fails** for the two ~1.8 GB files (`Cache.put`: "Unexpected internal error"): every visit downloads 3.65 GB again |
| OPFS cache (custom cache in the page) | Works: 3.67 GB stored; later loads take **8–9 s** (6 s with JS embeddings) |
| Embeddings on CPU (wasm) | Fails: `GatherBlockQuantized` has no wasm kernel |
| Embeddings in JS from OPFS (2026-12-09, see below) | Exact (max difference 2e-6 against the GPU session); 33 ms for 23 new tokens, rows cached after |
| GPU memory | Embeddings on GPU: about 4.7 GB for the page at peak, 5.7 of 6.1 GB on the card. **Embeddings in JS: about 3 GB, 4.0–4.2 GB on the card** |
| RAM | about 5.8 GB for the page's process while loading |
| Prompt reading | 543–1,328 tokens; first token after 1.7–5.2 s |
| Generation | 17–19 tokens/s (18–21 with JS embeddings) |
| Time per step | plan 8–14 s, answer 5–17 s: **about 15–30 s per question** (Ollama E2B on the same GPU: 3–4 s) |

## Quality

**Plans.** After the code rules in `engine.py`, 9 of 10 browser plans
select exactly the same boreholes and sites as Ollama E2B's plans. The
10th (the favourability question) adds the 7 Pb-Zn sites as extra
evidence, which does no harm. One mistake surfaced first in the browser:
a Pb/Zn filter added to "boreholes deeper than 500 m" (1 hole instead
of 4). It led to a new rule: a substance filter is kept only when the
question names a substance. Before that rule, 8 of 10 matched.

**Answers.** All 10 produced (over three page loads, see below), citing
valid tags, in the question's language. Slips:

- barite: names one of the five formations only;
- gold: writes an invalid tag (`[S-index]`, removed by the citation check)
  and "4 sites" on a formation that has 9;
- lead veins: calls borehole collars "carottes de forage" (cores).

Comparable to Ollama E2B's answers, slightly thinner.

## Stability on a 6 GB card, and the fix

**First runs (2026-12-08).** Four long answers in a row ran, the fifth
failed with `VK_ERROR_OUT_OF_DEVICE_MEMORY`; each failed answer ran fine
after a reload. With the live map open in another tab, the very first
answer failed. After the error the WebGPU device is lost and the page
must reload.

**Cause (2026-12-09).** Not a slow leak. GPU memory, logged every second
with `nvidia-smi`: about 1 GB before loading, 5.4–5.5 GB after the first
prompt, then a slow climb to 5.7 GB as longer prompts need bigger
buffers. The card has 6.1 GB, so a slightly longer prompt or any other GPU
user tips it over. ONNX Runtime's buffer cache modes do not help:
`lazyRelease` frees buffers between runs but peaks at 5.74 GB during
prompt reading and failed on the first answer.

**Fix: the per-layer embeddings leave the GPU.** `embed_tokens` is two
4-bit table lookups (`GatherBlockQuantized`, blocks of 32 with a scale
and a zero point, times a constant). The page now does them in JS,
reading only the rows it needs from the cached `embed_tokens_q4.onnx_data`
in OPFS (`embedJs` in `web/src/spike/llm.ts`). That took two findings:

- `session.release()` does not return the session's GPU memory, so the
  embedding session must never be created. Gemma 4's config names
  `Gemma4ForConditionalGeneration`, which makes Transformers.js load
  `embed_tokens` for any `*ForCausalLM` class; the page relabels the
  config as `GemmaForCausalLM` and loads `decoder_model_merged` as its
  single session, then wraps `forward` to add `inputs_embeds` and
  `per_layer_inputs`.
- The file layout (offsets of the six tensors) comes from the graph's
  external-data entries and holds for the `q4` file only; `q4f16` would
  need its own offsets and fp16 scales.

**Result.** 38 runs in a row (10 plans and 9 answers, twice) with the 3D
map rendering and being moved in a front tab: no error, card peak 5.5 GB
of 6.1, typically 4.1–4.6 GB. Both passes give the same text, word for
word, and the 10 plans are identical to the GPU-embedding plans of
2026-12-08. Plan 7–13 s, answer 4.5–15 s.

## Verdict

It works, now also on a 6 GB GPU next to the 3D map: download once
(3.65 GB), 6 s to start, 15–30 s per question, plans as good as Ollama
E2B's thanks to the code rules.

## Follow-up (2026-12-09): on the map

The engine is ported to TypeScript (`web/src/ask/`) and the map's "Ask the
map" panel offers the model as an opt-in where WebGPU is available:

- prompts, lists and patterns come from the Python engine (`spec.json`), and
  tests replay the Python engine's plans, evidence, citation checks and
  results (`fixtures.json`): identical text on all 10 evidence cases,
  including a selected favourability cell;
- the legend search is BM25 over the legend with a small geology glossary,
  instead of `embeddinggemma`. On 28 queries it shares only 23 of 112
  formations with the embedding search, but the embedding search is often
  wrong itself: it returns granites for "Muschelkalk", alluvium for "oldest
  rocks", sands for "sandstone". The keyword search finds the right rocks
  where the words exist, and nothing rather than random formations
  otherwise. The legend names no ore mineral, so "galena", "sphalerite",
  "baryte" and the like are sent to the mineralised veins (as "ore" is),
  and "Muschelkalk" to "Trias moyen", the legend's own words for it;
- the model runs in a Web Worker, with a 2-minute timeout that restarts it
  if the GPU is lost; it reloads by itself from OPFS on later visits once
  the visitor has opted in;
- a new plan rule from testing on the map: an unfiltered list of every
  borehole or site is kept only when the question names boreholes or
  sites (E2B included all 347 boreholes for "why does the selected cell
  rank where it does?").

Not done: the `q4f16` file layout (every GPU uses `q4`, 1.86 GB decoder);
a check on other GPUs and browsers; the spike page stays as the benchmark.

## Follow-up (2026-12-09): Chrome's built-in model

Chrome's Prompt API (`LanguageModel`, stable for web pages since Chrome
148) runs Gemini Nano on the visitor's computer, downloaded once by Chrome
for all sites. Tested in Chrome 159 on the same GTX 1660 Ti (6 GB), Nano
component 2025.8.8, with the recorded questions and evidence:

| | Gemini Nano | Gemma 4 E2B in the page |
|---|---|---|
| Start | 2–4 s, nothing to download if Chrome has it | 6 s from OPFS after a 3.65 GB download |
| Plan | 3–9 s | 8–14 s |
| Answer | 2.6–8 s (first words after 0.4–1.4 s) | 5–17 s |
| GPU memory | about 2.9 GB | about 3 GB |

- **Plans need the schema.** Without `responseConstraint`, 9 of 11 replies
  were a JSON schema, not a plan. With it, 9 of 10 matched E2B's records
  and the 10th added harmless evidence (like E2B in the browser).
- **Plans vary between runs** (web pages cannot set the temperature). One
  of four runs of "which rocks host the lead-zinc" listed every substance,
  which the engine reads as "any". New rule, in both engines: a substance
  filter keeps exactly the substances the question names.
- **It rarely writes a legend phrase** under the schema (1 plan in 14). The
  engine already searches the legend with the question's words when the
  filters match nothing, which covers rock-only questions.
- **Answers** are as accurate as E2B's, with similar slips (a wrong
  formation name, "sixteen" for 64 boreholes, "carottes" for collars), and
  it answered French questions in English: the Chrome path adds "Réponds en
  français." to French questions.
- **It shares the GPU with the page.** With Gemma loaded in another tab,
  Nano ran out of memory three times, after which Chrome disables it for
  that Chrome version (`model_crash_count` in Chrome's `Local State`).
  The panel never loads Gemma where Chrome's model is available. The model
  service also dropped one prompt (`UnknownError`), so a failed prompt is
  retried once with a new session.

