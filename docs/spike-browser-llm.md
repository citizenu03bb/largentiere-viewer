# Spike: Ask the map with Gemma 4 E2B in the browser

Question: can the live map offer "Ask the map" as an opt-in, with the model
running in the visitor's browser (WebGPU), no server and no API key?

Date: 2026-12-09. Branch `spike/browser-llm`. Page: `web/spike.html`
(`npm run dev`, then `/spike.html`; `?from=N` starts at question N).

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
| OPFS cache (custom cache in the page) | Works: 3.67 GB stored; later loads take **8–9 s** |
| Embeddings on CPU (wasm) | Fails: `GatherBlockQuantized` has no wasm kernel. Both parts must go on the GPU |
| GPU memory | 3.9 GB for the browser with the model loaded (4.7 of 6 GB used on the card) |
| RAM | about 5.8 GB for the page's process while loading |
| Prompt reading | 543–1,328 tokens; first token after 1.7–5.2 s |
| Generation | 17–19 tokens/s |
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

## Stability: the blocker on a 6 GB card

- **Memory builds up across questions.** Four long answers in a row run,
  the fifth fails with `VK_ERROR_OUT_OF_DEVICE_MEMORY`. Each answer that
  failed in a sequence runs fine after a reload (question 5: 1,166 tokens;
  question 10: 1,328 tokens). After an out-of-memory error the WebGPU
  device is lost and the page must be reloaded (8–9 s from OPFS).
- **The 3D map competes for the same memory.** With the live map open in
  another tab, the very first answer ran out of memory.

Not investigated: whether the build-up is in the page (tensors not
disposed after `generate`) or in ONNX Runtime's WebGPU buffer cache.

## Verdict

It works: download once, 8–9 s to start, 15–30 s per question, plans as
good as Ollama E2B's thanks to the code rules. On this 6 GB GPU without
f16 it is at the limit, and would need, before going public:

1. the OPFS cache (Cache API cannot hold the weights);
2. a fix for the memory build-up (dispose outputs, or recreate the
   session after N questions), tested over 20+ questions;
3. the 3D view paused or switched to 2D while the model runs;
4. the opt-in offered only with WebGPU, with a note that 8 GB of GPU
   memory and f16 support are advised;
5. the engine ported to TypeScript (filters, rules, evidence, citation
   check) and a legend search without `embeddinggemma`, or with it in the
   browser too (another download).

Items 1–4 are about a day; item 5 is the larger part, 1–2 days.
