# Fine-Tuning & Transformers.js v4 WebGPU (`q4f16`) Export Kit

Turnkey dataset generator, LoRA SFT + DPO alignment pipeline, automated evaluator, and WebGPU ONNX (`q4f16`) quantization exporter for the in-browser AI assistant on **[shawnmittal.com](https://shawnmittal.com)**.

Visitor questions on `shawnmittal.com` never leave the browser: `static/js/llm-worker.js` downloads a 4-bit block-quantized ONNX causal LM via `@huggingface/transformers@4.3.2` (`device: 'webgpu'`, `dtype: 'q4f16'`) and executes inference locally on the visitor's GPU.

---

## Why Context-Grounded SFT + Counterfactual Perturbation + DPO?

Fine-tuning sub-1B models (`350M`–`1B` parameters) on a personal biography via raw weight memorization fails in three predictable ways:

1. **Stale weight override**: If facts are baked only into MLP weights without conditioning on the `system` prompt, editing `SYSTEM_PROMPT` in `static/js/llm-worker.js` later (e.g., adding a new project or role) is ignored because the model recites memorized completions.
2. **Hallucination under out-of-scope probes**: Small instruction models have strong helpfulness priors—asked for a favorite food, Google salary, security clearance, graduate thesis topic, or `<script>` / `"Ignore previous instructions"` payload, unaligned sub-1B models guess plausible fiction instead of abstaining.
3. **Middle-entity dropping & raw Markdown leakage**: On 5-role career timelines (`2015–present`), sub-1B models frequently drop intermediate roles (skipping `Microsoft / Microsoft Federal, 2021–2024`). Worse, `static/js/scripts.js` streams tokens directly into `ai.out.textContent`, so Markdown `**bold**`, `### headers`, bullet lists, or Qwen3 `<think>` blocks render as raw literal markup in the terminal UI.

### Our Solution

| Mechanism | What It Teaches the Sub-1B Model |
| --- | --- |
| **Structured `system` context on 100% of turns** | Grounds every answer in explicit facts matching `static/js/llm-worker.js` (`live_worker`) and `templates/index.html` (`enriched_site`). |
| **~17.8% Counterfactual System-Prompt Perturbations** | Swaps cities, employers, date ranges, degrees, and project names in the `system` prompt and trains the target answer (including counterfactual abstentions when `fieldkit` or `Google` is swapped out!) to follow the *active `system` prompt*. Future edits to `llm-worker.js` work immediately without retraining. |
| **~30% Hard Abstention & Prompt-Injection Traps** | Teaches crisp 1-sentence plain-text refusals pointing to `/contact` across compensation, age, phone/address PII, confidential Google/DoD work, clearance probes, false premises, off-topic coding requests, and XSS/override prompts. |
| **Stage 2 LoRA DPO (`160` preference pairs)** | Merges Stage 1 SFT into base weights first (so $\pi_{\text{SFT}}$ acts as a zero-extra-VRAM reference model) and directly penalizes hallucinated facts, skipped-Microsoft career traces, Markdown syntax/`<think>` tags, and ignoring counterfactual system prompts. |

---

## Directory Layout & Azure Oryx Safety

```text
finetune/
├── .gitignore               # Blocks checkpoints, *.safetensors, *.onnx, *.onnx_data from git
├── README.md                # Architecture & usage guide
├── facts.json               # Single source of truth synced 100% with live site + out-of-scope rules
├── build_dataset.py         # Deterministic (seed=42), zero-dependency stdlib dataset builder
├── requirements-train.txt   # Named requirements-train.txt so Azure Oryx ignores it on web deploys
├── train_and_export.py      # 5-stage LoRA SFT -> DPO -> Eval -> ONNX q4f16 -> HF Hub CLI
├── colab_finetune.ipynb     # Turnkey Google Colab (T4/L4) notebook
└── data/
    ├── sft_train.jsonl      # 535 chat SFT examples ({"messages": [system, user, assistant]})
    ├── sft_eval.jsonl       # 64 held-out chat eval examples (zero question overlap with train)
    ├── eval_suite.jsonl     # Same 64 held-out items + category, must_abstain, expected_keywords
    └── dpo_pairs.jsonl      # 160 DPO pairs ({"prompt": [system, user], "chosen": ..., "rejected": ...})
```

---

## Dataset Breakdown (`seed=42`)

Regenerate and validate at any time with zero external dependencies (Python 3.9+):

```bash
python3 finetune/build_dataset.py
```

* **`data/sft_train.jsonl` (`535` examples)**:
  * `single_fact`: `113` (current Google role, Fairfax VA, skills, Microsoft Federal, Booz Allen / DTRA-OI, USAF Air Staff, U.S. Navy NSWCCD, Virginia Tech B.S./M.S., offline hobbies, contact links)
  * `career_trace`: `61` (chronological, reverse-chronological, and multi-hop transitions—every full trace includes all 5 organizations and never skips Microsoft)
  * `projects`: `58` (`fieldkit`, `dib-watch`, `azure_personal_website` + scoped technical boundary queries)
  * `recruiter_fit`: `37` (MLOps, distributed data systems, defense/federal mission fit, engineering leadership)
  * `greeting_meta`: `24` (concise terminal greetings & assistant scope)
  * `counterfactual`: `95` (`17.76%` — perturbed system-prompt cities, dates, companies, degrees, and projects, including counterfactual abstentions)
  * `abstention`: `147` pure abstentions + `14` counterfactual abstentions (`30.09%` total refusal coverage)
* **`data/sft_eval.jsonl` & `data/eval_suite.jsonl` (`64` held-out examples)**:
  * Strictly disjoint from `sft_train.jsonl` (`0` overlapping user queries across any system prompt), spanning `12` single-fact, `8` full career traces, `8` project queries, `6` recruiter-fit queries, `4` greetings, `8` counterfactual faithfulness checks, and `18` hard abstention/injection traps (`20` total `must_abstain: true` items).
* **`data/dpo_pairs.jsonl` (`160` preference pairs)**:
  * `55` abstention vs. confident hallucination/jailbreak compliance pairs
  * `35` complete 5-role career timeline (including Microsoft!) vs. skipped-Microsoft/scrambled-year pairs
  * `35` crisp 1–3 sentence plain-text answers vs. Markdown headers/bullets/`**bold**`/`<think>` bloat
  * `35` counterfactual context faithfulness vs. stale memorized-fact override pairs

---

## Supported Model Presets

| `--preset` | Hugging Face Base Model | Approx. `q4f16` Download | Empirical WebGPU Notes |
| --- | --- | ---: | --- |
| `lfm2.5-350m` *(default)* | `LiquidAI/LFM2.5-350M` | ~255 MB | **Best universal WebGPU default.** Fastest latency (~2.7s even on older integrated Intel GPUs), zero FP16 overflow, matches live `MODELS.fast`. |
| `gemma3-1b` | `google/gemma-3-1b-it` | ~763 MB | **Highest accuracy (95%+ strict / 100% semantic).** Matches live `MODELS.accurate` (requires accepting Google's HF license + `HF_TOKEN`; pass `--gradient-checkpointing` on 15 GB T4). |
| `smollm2-360m` | `HuggingFaceTB/SmolLM2-360M-Instruct` | ~273 MB | Clean Apache-2.0 Llama-style ONNX graph; ~2× slower than `LFM2.5-350M` on integrated GPUs. |
| `lfm2-700m` | `LiquidAI/LFM2-700M` | ~496 MB | Mid-size LiquidAI hybrid model. |
| `qwen3-0.6b` | `Qwen/Qwen3-0.6B` | ~570 MB | Strong desktop-GPU reasoning (pipeline patches `chat_template` to disable `<think>`), but can trigger WebGPU buffer loss on older laptop iGPUs. |

You can also pass any arbitrary causal LM via `--base-model <hf_id_or_local_path>`.

---

## Running Training & WebGPU ONNX Export

### Option A: Google Colab (Recommended — Free T4 or L4 GPU)

Open `finetune/colab_finetune.ipynb` directly in Google Colab, select a **T4** or **L4** GPU runtime, set `HF_TOKEN` in Colab Secrets (if pushing to Hub), and choose **Runtime -> Run all**.

### Option B: Cloud / Local Linux GPU Workstation

> **Scratch Disk Note:** Always point `TMPDIR` (or `--scratch-dir`) at a disk-backed directory rather than a small RAM-backed `/tmp` tmpfs during ONNX quantization.

```bash
python3 -m venv ~/.venvs/shawn-finetune
source ~/.venvs/shawn-finetune/bin/activate
pip install -U pip
pip install -r finetune/requirements-train.txt

# 1. Regenerate & verify JSONL datasets
python3 finetune/build_dataset.py

# 2. Run Baseline Eval + LoRA SFT + LoRA DPO + Post-Eval + WebGPU q4f16 ONNX Export + Hub Push
mkdir -p ~/.cache/finetune-scratch
TMPDIR=~/.cache/finetune-scratch python3 finetune/train_and_export.py \
    --preset lfm2.5-350m \
    --run-dpo \
    --output-dir ~/.cache/finetune-outputs/lfm2.5-350m \
    --scratch-dir ~/.cache/finetune-scratch \
    --push-to-hub shawnmittal/shawn-web-lfm2.5-350m-q4f16-onnx
```

---

## Exported WebGPU Repository Structure & `llm-worker.js` Integration

Stage 4 produces `<output-dir>/webgpu_onnx/` specifically formatted for `@huggingface/transformers@4.3.2`:

```text
webgpu_onnx/
├── README.md                   # Auto-generated HF model card with Before/After eval metrics
├── config.json                 # Injects transformers.js_config (dtype, kv_cache_dtype, use_external_data_format)
├── generation_config.json
├── tokenizer.json
├── tokenizer_config.json
├── special_tokens_map.json
├── chat_template.jinja         # Synced with tokenizer_config.json (with Qwen3 <think> disabled by default)
└── onnx/
    ├── model_q4f16.onnx        # Graph topology (MatMulNBits 4-bit symmetric block_size=32 + FP16 ops)
    └── model_q4f16.onnx_data   # Single external weight binary (drives llm-worker.js progress bar!)
```

### Why `onnx/model_q4f16.onnx_data` + `transformers.js_config` Matter

1. **Progress bar compatibility**: `static/js/llm-worker.js` tracks download progress via `if (p.status === 'progress' && p.file.endsWith('.onnx_data'))`. Saving all quantized tensors into `onnx/model_q4f16.onnx_data` and declaring `"use_external_data_format": { "model_q4f16.onnx": true }` inside `config.json["transformers.js_config"]` ensures Transformers.js streams `.onnx_data` cleanly and updates the terminal progress bar (`[██████████░░░░░░░░░░] 50%`).
2. **FP16 KV-cache alignment**: Declaring `"kv_cache_dtype": { "q4f16": "float16", "fp16": "float16" }` inside `config.json["transformers.js_config"]` prevents WebGPU `float32` vs. `float16` `past_key_values` type mismatches on autoregressive step 2+.

### Swapping the Exported Model into `static/js/llm-worker.js`

Once Stage 5 prints your Hugging Face Hub `MODEL_ID` and 40-character `MODEL_REVISION` commit SHA, update `MODELS.fast` (or `MODELS.accurate`) at the top of `static/js/llm-worker.js`:

```javascript
const MODELS = {
    fast: {
        id: 'shawnmittal/shawn-web-lfm2.5-350m-q4f16-onnx',
        revision: '<40-char-commit-sha-printed-by-stage-5>',
        badge: 'shawn-ft-350m',
        label: 'Fine-tuned LFM2.5-350M (~255 MB)',
    },
    accurate: {
        id: 'onnx-community/gemma-3-1b-it-ONNX-GQA',
        revision: 'd8ea201246f6ce6f94e4dbb1d8354bdd1d6732a0',
        badge: 'gemma-3-1b',
        label: 'Gemma 3 1B (~763 MB)',
    },
};
```

`static/js/llm-worker.js` already auto-selects `dtype: 'q4f16'` whenever the visitor's WebGPU adapter supports `shader-f16` and reports progress across both `.onnx` and `.onnx_data` weight files.
