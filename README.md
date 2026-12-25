# personal-site

Source for **[shawnmittal.com](https://shawnmittal.com)** — an interactive terminal-themed personal website served by Flask on Azure App Service, with an opt-in language model running entirely in the visitor's browser over WebGPU.

## Overview

- **Zero-dependency frontend:** ~11 KB of standalone CSS (`static/css/styles.css`) and vanilla JS (`static/js/scripts.js`), styled after the Antigravity CLI (`agy`) TUI with dark/light themes, responsive desktop/mobile ASCII banners, `/` prompt focus, `Tab` autocomplete, and `↑`/`↓` command history.
- **Immediate readability + live commands:** Renders `/about`, `/projects`, and `/experience` on initial page load so visitors don't need to type anything, while supporting interactive slash commands (`/ask`, `/model`, `/about`, `/projects`, `/experience`, `/education`, `/offline`, `/contact`, `/theme`, `/clear`, `/reset`).
- **Client-side WebGPU inference:** Natural-language questions run inside a Web Worker (`static/js/llm-worker.js`) using `@huggingface/transformers` (`onnxruntime-web` WebGPU backend). No API keys or server-side inference are used, and nothing downloads until a visitor explicitly loads a model.

## In-Browser WebGPU Models

Visitors can pick or switch tiers via `/model`:

| Tier | Model | Quantization & Download | Notes |
| --- | --- | --- | --- |
| `fast` *(default)* | `onnx-community/LFM2.5-350M-ONNX` | `q4f16` (~255 MB) | Universal default across desktop and mobile WebGPU browsers; cached in browser Cache Storage after first load. |
| `accurate` *(desktop)* | `onnx-community/gemma-3-1b-it-ONNX-GQA` | `q4f16` (~763 MB) | Higher multi-hop synthesis capacity; restricted to desktop browsers to stay within mobile WebKit's ~1.4 GB per-tab Jetsam memory ceiling during ONNX initialization. |

Key worker details in [`static/js/llm-worker.js`](static/js/llm-worker.js):

- **Immutable revisions:** Weight fetches are pinned to 40-character Hugging Face commit SHAs.
- **Hardware-aware precision:** Selects `q4f16` when the WebGPU adapter supports `shader-f16`, falling back to `q4` otherwise.
- **Topic-recency grounding & closed-world guardrails:** Reorders matching biography fact cards closest to the active query to reduce small-model attention drop, and short-circuits unlisted private/confidential probes and prompt-injection patterns to `/contact`.

## Fine-Tuning & WebGPU ONNX Export (`finetune/`)

[`finetune/`](finetune/README.md) contains a self-contained dataset generator, LoRA SFT + DPO training script, automated evaluator, and 4-bit `q4f16` ONNX exporter targeting `@huggingface/transformers`:

- `finetune/facts.json` & `finetune/build_dataset.py` — Deterministic (`seed=42`), stdlib-only generator producing `535` SFT examples (including ~18% counterfactual system-prompt perturbations for context faithfulness and ~30% abstention traps), `160` DPO preference pairs, and `64` held-out eval items.
- `finetune/train_and_export.py` — Runs baseline evaluation, LoRA SFT, optional LoRA DPO, adapter merge, post-training evaluation, ONNX `MatMulNBits` (`block_size=32`) + FP16 quantization (`onnx/model_q4f16.onnx*`), and optional Hugging Face Hub upload.
- `finetune/colab_finetune.ipynb` — Turnkey notebook for running training and export on a Colab T4/L4 GPU: [Open in Colab](https://colab.research.google.com/github/shawnmittal/personal-site/blob/main/finetune/colab_finetune.ipynb).

See [`finetune/README.md`](finetune/README.md) for full details.

## Repository Layout

```text
.
├── app.py                        # Minimal Flask entrypoint (/ and /index)
├── requirements.txt              # Web runtime dependencies (Flask)
├── templates/
│   └── index.html                # Terminal UI markup
├── static/
│   ├── css/styles.css            # Dark/light TUI stylesheet
│   ├── img/favicon.ico
│   └── js/
│       ├── scripts.js            # Slash commands, autocomplete, history, worker UI
│       └── llm-worker.js         # WebGPU Transformers.js worker & grounding logic
├── finetune/                     # Dataset builder, LoRA SFT/DPO trainer, q4f16 ONNX exporter
└── .github/workflows/
    └── development_shawn-personal-website.yml
```

## Local Development

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
flask --app app run --debug
```

Open `http://127.0.0.1:5000` in a WebGPU-capable browser (Chrome, Edge, or Safari).

## Deployment

Pushes and merged PRs to `main` trigger [`.github/workflows/development_shawn-personal-website.yml`](.github/workflows/development_shawn-personal-website.yml), which verifies dependency installation and `GET /` via Flask's test client, packages the runtime files (excluding `finetune/`), and deploys to Azure App Service.
