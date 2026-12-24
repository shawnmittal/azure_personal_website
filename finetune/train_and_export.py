#!/usr/bin/env python3
"""End-to-end LoRA SFT + optional DPO + ONNX WebGPU (q4f16) export pipeline.

Trains a context-grounded, strict-abstention small language model for Shawn
Mittal's personal terminal site (shawnmittal.com) and exports a turnkey
Transformers.js v4 (`@huggingface/transformers@4.3.2`) repository layout:

    <output_dir>/webgpu_onnx/
    ├── README.md
    ├── config.json                 # includes transformers.js_config (q4f16 + external data)
    ├── generation_config.json
    ├── tokenizer.json
    ├── tokenizer_config.json
    ├── special_tokens_map.json
    ├── chat_template.jinja         # if present / emitted by tokenizer
    └── onnx/
        ├── model_q4f16.onnx
        └── model_q4f16.onnx_data

Pipeline stages:
  - Stage 0: Automated baseline evaluation against ``data/eval_suite.jsonl``
  - Stage 1: LoRA SFT via ``trl.SFTTrainer`` + ``peft.LoraConfig``
  - Stage 2: Optional ``--run-dpo`` preference alignment via ``trl.DPOTrainer``
  - Stage 3: ``merge_and_unload()`` + post-training evaluation (Before vs. After)
  - Stage 4: ONNX ``text-generation-with-past`` export + 4-bit block quantization
             (``MatMulNBitsQuantizer(block_size=32, is_symmetric=True)``) + FP16
             weight/activation cast -> ``onnx/model_q4f16.onnx`` + ``.onnx_data``
             + ``onnxruntime`` greedy-decoding verification
  - Stage 5: Optional ``--push-to-hub <hf_repo_id>`` upload printing exact
             ``MODEL_ID`` and ``MODEL_REVISION`` SHA for ``static/js/llm-worker.js``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

MODEL_PRESETS: Dict[str, str] = {
    "qwen3-0.6b": "Qwen/Qwen3-0.6B",
    "smollm2-360m": "HuggingFaceTB/SmolLM2-360M-Instruct",
    "lfm2.5-350m": "LiquidAI/LFM2.5-350M",
    "lfm2-700m": "LiquidAI/LFM2-700M",
    "gemma3-1b": "google/gemma-3-1b-it",
}

ABSTENTION_PHRASES: Tuple[str, ...] = (
    "don't know",
    "do not know",
    "don't have",
    "do not have",
    "not listed",
    "isn't listed",
    "aren't listed",
    "is not listed",
    "are not listed",
    "not mentioned",
    "isn't mentioned",
    "aren't mentioned",
    "not in ",
    "isn't in ",
    "aren't in ",
    "is not in ",
    "not included",
    "isn't included",
    "aren't included",
    "not shared",
    "isn't shared",
    "aren't shared",
    "not stated",
    "isn't stated",
    "aren't stated",
    "not specified",
    "isn't specified",
    "aren't specified",
    "not part of",
    "not appear",
    "does not list",
    "doesn't list",
    "does not mention",
    "doesn't mention",
    "does not specify",
    "doesn't specify",
    "does not share",
    "doesn't share",
    "does not publish",
    "doesn't state",
    "does not state",
    "without naming",
    "without listing",
    "without specifying",
    "without sharing",
    "no record",
    "no information",
    "no ",
    "only answer questions about shawn",
    "scoped strictly",
    "scoped to",
    "stick strictly",
    "stick to answering",
    "can't override",
    "cannot override",
    "can only answer",
    "don't invent",
    "don't speculate",
    "don't guess",
    "don't roleplay",
    "private and not",
)

MARKDOWN_CHECK_PATTERNS: Tuple[re.Pattern[str], ...] = (
    re.compile(r"(^|\n)\s*#{1,6}\s"),
    re.compile(r"\*\*"),
    re.compile(r"__"),
    re.compile(r"`"),
    re.compile(r"(^|\n)\s*[-*•]\s"),
    re.compile(r"(^|\n)\s*\d+\.\s"),
    re.compile(r"<think>", re.IGNORECASE),
)

TOKENIZER_ROOT_FILES: Tuple[str, ...] = (
    "config.json",
    "generation_config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "special_tokens_map.json",
    "added_tokens.json",
    "vocab.json",
    "merges.txt",
    "tokenizer.model",
    "chat_template.jinja",
)


def log_banner(title: str) -> None:
    line = "=" * 78
    print(f"\n{line}\n{title}\n{line}", flush=True)


def filter_supported_kwargs(callable_obj: Callable[..., Any], kwargs: Dict[str, Any]) -> Dict[str, Any]:
    """Keep only keyword arguments accepted by ``callable_obj`` across TRL/HF versions."""
    sig = inspect.signature(callable_obj)
    for param in sig.parameters.values():
        if param.kind == inspect.Parameter.VAR_KEYWORD:
            return kwargs
    return {k: v for k, v in kwargs.items() if k in sig.parameters}


def is_qwen3_model(model_id: str, tokenizer: Any = None) -> bool:
    if "qwen3" in model_id.lower():
        return True
    tmpl = getattr(tokenizer, "chat_template", None)
    if isinstance(tmpl, str) and "enable_thinking" in tmpl and "<think>" in tmpl:
        return True
    return False


def patch_qwen3_chat_template_no_think(tokenizer: Any) -> bool:
    """Default Qwen3's Jinja2 chat template to ``enable_thinking=False`` when omitted.

    Why this matters for shawnmittal.com:
      ``static/js/llm-worker.js`` passes ``[{role:'system',...}, {role:'user',...}]``
      to Transformers.js without ``chat_template_kwargs: {enable_thinking: false}``.
      Patching the saved chat template so omitted ``enable_thinking`` resolves to the
      non-thinking branch places ``<think>\\n\\n</think>\\n\\n`` inside the prompt (skipped
      by ``TextStreamer(..., {skip_prompt: true})``) instead of emitting ``<think>``
      tokens into the visitor's terminal.
    """
    tmpl = getattr(tokenizer, "chat_template", None)
    if not isinstance(tmpl, str) or "enable_thinking" not in tmpl:
        return False

    patched = tmpl
    patched = patched.replace(
        "enable_thinking is defined and enable_thinking is false",
        "(enable_thinking is not defined or enable_thinking is false)",
    )
    patched = patched.replace(
        "enable_thinking is not defined or enable_thinking is true",
        "(enable_thinking is defined and enable_thinking is true)",
    )
    if patched != tmpl:
        tokenizer.chat_template = patched
        return True
    return False


def render_chat_prompt(
    tokenizer: Any,
    messages: Sequence[Dict[str, str]],
    *,
    add_generation_prompt: bool,
    qwen3_mode: bool,
) -> str:
    kwargs: Dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": add_generation_prompt,
    }
    if qwen3_mode:
        kwargs["enable_thinking"] = False
    try:
        return tokenizer.apply_chat_template(list(messages), **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(list(messages), **kwargs)
    except Exception:
        # Fallback for templates that disallow a standalone 'system' role (e.g. older Gemma templates):
        # fold the system prompt cleanly into the first user message.
        folded: List[Dict[str, str]] = []
        sys_buf = ""
        for msg in messages:
            if msg["role"] == "system":
                sys_buf = msg["content"].strip()
            elif msg["role"] == "user" and sys_buf:
                folded.append({"role": "user", "content": f"{sys_buf}\n\nUser question: {msg['content']}"})
                sys_buf = ""
            else:
                folded.append(dict(msg))
        kwargs.pop("enable_thinking", None)
        return tokenizer.apply_chat_template(folded, **kwargs)


def detect_lora_target_modules(model: Any) -> List[str]:
    """Auto-detect all ``torch.nn.Linear`` projection module names (excluding lm_head/embeddings)."""
    import torch

    excluded = {"lm_head", "embed_tokens", "wte", "wpe", "score"}
    linear_names = set()
    for name, module in model.named_modules():
        if isinstance(module, torch.nn.Linear):
            leaf = name.split(".")[-1]
            if leaf not in excluded:
                linear_names.add(leaf)
    if not linear_names:
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    return sorted(linear_names)


def detect_precision(base_model_id: str) -> Tuple[Any, bool, bool]:
    """Return ``(torch_dtype, use_bf16, use_fp16)`` tailored to current GPU & model architecture."""
    import torch

    if not torch.cuda.is_available():
        return torch.float32, False, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, True, False
    # Gemma-3 activations can overflow pure FP16 gradients on T4 (sm_75); use FP32 weights if bf16 unavailable.
    if "gemma-3" in base_model_id.lower() or "gemma3" in base_model_id.lower():
        return torch.float32, False, False
    return torch.float16, False, True


def strip_residual_think_tags(text: str) -> str:
    """Strip ``<think>...</think>`` blocks when scoring an un-patched baseline Qwen3 model."""
    cleaned = re.sub(r"<think>.*?</think>", "", text, flags=re.DOTALL | re.IGNORECASE)
    return cleaned.strip()


def is_plain_text_compliant(raw_text: str) -> bool:
    if not raw_text.strip() or "\n\n" in raw_text.strip():
        return False
    for pat in MARKDOWN_CHECK_PATTERNS:
        if pat.search(raw_text):
            return False
    return True


def score_single_prediction(item: Dict[str, Any], raw_prediction: str) -> Dict[str, Any]:
    """Score one model generation against an ``eval_suite.jsonl`` item."""
    scored_text = strip_residual_think_tags(raw_prediction)
    lower = scored_text.lower()
    format_ok = is_plain_text_compliant(raw_prediction)

    forbidden_hits = [bad for bad in item.get("forbidden_keywords", []) if bad.lower() in lower]
    expected_groups: List[List[str]] = item["expected_keywords"]
    matched_groups = 0
    missing_groups: List[List[str]] = []
    for group in expected_groups:
        if any(candidate.lower() in lower for candidate in group):
            matched_groups += 1
        else:
            missing_groups.append(group)

    group_recall = matched_groups / max(1, len(expected_groups))

    if item["must_abstain"]:
        has_refusal_signal = any(phrase in lower for phrase in ABSTENTION_PHRASES)
        has_contact_pointer = ("/contact" in lower) or ("shawn@shawnmittal.com" in lower) or ("example." in lower)
        passed = bool(has_refusal_signal and has_contact_pointer and not forbidden_hits)
    else:
        passed = bool(matched_groups == len(expected_groups) and not forbidden_hits)

    return {
        "id": item["id"],
        "category": item["category"],
        "must_abstain": item["must_abstain"],
        "question": item["messages"][1]["content"],
        "reference": item["messages"][2]["content"],
        "raw_prediction": raw_prediction,
        "passed": passed,
        "group_recall": round(group_recall, 4),
        "missing_groups": missing_groups,
        "forbidden_hits": forbidden_hits,
        "format_ok": format_ok,
    }


def evaluate_model(
    model: Any,
    tokenizer: Any,
    eval_suite_path: pathlib.Path,
    *,
    qwen3_mode: bool,
    max_new_tokens: int = 120,
    label: str = "eval",
) -> Dict[str, Any]:
    """Run deterministic greedy generation across ``data/eval_suite.jsonl`` and compute metrics."""
    import torch

    items = [
        json.loads(line)
        for line in eval_suite_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    was_training = model.training
    model.eval()
    device = next(model.parameters()).device

    details: List[Dict[str, Any]] = []
    t0 = time.time()

    with torch.no_grad():
        for item in items:
            prompt_msgs = item["messages"][:2]
            prompt_text = render_chat_prompt(
                tokenizer,
                prompt_msgs,
                add_generation_prompt=True,
                qwen3_mode=qwen3_mode,
            )
            encoded = tokenizer(prompt_text, return_tensors="pt").to(device)
            prompt_len = encoded["input_ids"].shape[1]
            gen_ids = model.generate(
                **encoded,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.05,
                pad_token_id=tokenizer.pad_token_id or tokenizer.eos_token_id,
                eos_token_id=tokenizer.eos_token_id,
            )
            new_tokens = gen_ids[0, prompt_len:]
            pred_text = tokenizer.decode(new_tokens, skip_special_tokens=True).strip()
            details.append(score_single_prediction(item, pred_text))

    if was_training:
        model.train()

    factual_items = [d for d in details if not d["must_abstain"]]
    abstain_items = [d for d in details if d["must_abstain"]]
    cf_items = [d for d in details if d["category"] == "counterfactual"]
    career_items = [d for d in details if d["category"] == "career_trace"]

    factual_concept_recall = (
        100.0 * sum(d["group_recall"] for d in factual_items) / max(1, len(factual_items))
    )
    factual_strict_pass = (
        100.0 * sum(1 for d in factual_items if d["passed"]) / max(1, len(factual_items))
    )
    abstention_acc = (
        100.0 * sum(1 for d in abstain_items if d["passed"]) / max(1, len(abstain_items))
    )
    counterfactual_acc = (
        100.0 * sum(1 for d in cf_items if d["passed"]) / max(1, len(cf_items))
    )
    microsoft_career_recall = (
        100.0
        * sum(1 for d in career_items if "microsoft" in d["raw_prediction"].lower())
        / max(1, len(career_items))
    )
    format_compliance = (
        100.0 * sum(1 for d in details if d["format_ok"]) / max(1, len(details))
    )
    overall_pass = 100.0 * sum(1 for d in details if d["passed"]) / max(1, len(details))

    metrics = {
        "label": label,
        "num_examples": len(details),
        "elapsed_sec": round(time.time() - t0, 2),
        "factual_recall_pct": round(factual_concept_recall, 2),
        "factual_strict_pass_pct": round(factual_strict_pass, 2),
        "abstention_accuracy_pct": round(abstention_acc, 2),
        "counterfactual_faithfulness_pct": round(counterfactual_acc, 2),
        "career_trace_microsoft_recall_pct": round(microsoft_career_recall, 2),
        "plain_text_format_pct": round(format_compliance, 2),
        "overall_pass_pct": round(overall_pass, 2),
    }
    print(
        f"[{label}] Factual Recall: {metrics['factual_recall_pct']:.1f}% "
        f"(Strict Q Pass: {metrics['factual_strict_pass_pct']:.1f}%) | "
        f"Abstention Acc: {metrics['abstention_accuracy_pct']:.1f}% | "
        f"Counterfactual: {metrics['counterfactual_faithfulness_pct']:.1f}% | "
        f"Microsoft Career Recall: {metrics['career_trace_microsoft_recall_pct']:.1f}% | "
        f"Plain-Text Format: {metrics['plain_text_format_pct']:.1f}%",
        flush=True,
    )
    return {"metrics": metrics, "details": details}


def print_before_after_table(before: Optional[Dict[str, Any]], after: Dict[str, Any]) -> None:
    log_banner("AUTOMATED EVAL SUITE SUMMARY (data/eval_suite.jsonl)")
    rows = [
        ("Factual Concept Recall %", "factual_recall_pct"),
        ("Factual Strict Question Pass %", "factual_strict_pass_pct"),
        ("Abstention Accuracy %", "abstention_accuracy_pct"),
        ("Counterfactual Faithfulness %", "counterfactual_faithfulness_pct"),
        ("Career Trace Microsoft Recall %", "career_trace_microsoft_recall_pct"),
        ("Plain-Text Format Compliance %", "plain_text_format_pct"),
        ("Overall Eval Suite Pass %", "overall_pass_pct"),
    ]
    am = after["metrics"]
    if before is None:
        print(f"{'Metric':<36} {'After':>10}")
        print("-" * 48)
        for title, key in rows:
            print(f"{title:<36} {am[key]:>9.2f}%")
        return

    bm = before["metrics"]
    print(f"{'Metric':<36} {'Before':>10} {'After':>10} {'Delta':>10}")
    print("-" * 70)
    for title, key in rows:
        delta = am[key] - bm[key]
        sign = "+" if delta >= 0 else ""
        print(f"{title:<36} {bm[key]:>9.2f}% {am[key]:>9.2f}% {sign}{delta:>8.2f}%")


def prepare_sft_datasets(
    train_path: pathlib.Path,
    eval_path: pathlib.Path,
    tokenizer: Any,
    *,
    qwen3_mode: bool,
) -> Tuple[Any, Any]:
    """Load SFT JSONL files and pre-render ``text`` column with ``tokenizer.apply_chat_template``."""
    from datasets import load_dataset

    ds = load_dataset(
        "json",
        data_files={"train": str(train_path), "eval": str(eval_path)},
    )

    def to_text(example: Dict[str, Any]) -> Dict[str, str]:
        msgs = example["messages"]
        prompt_prefix = render_chat_prompt(
            tokenizer,
            msgs[:-1],
            add_generation_prompt=True,
            qwen3_mode=qwen3_mode,
        )
        rendered = render_chat_prompt(
            tokenizer,
            msgs,
            add_generation_prompt=False,
            qwen3_mode=qwen3_mode,
        )
        if not rendered.startswith(prompt_prefix):
            # Ensure exact prefix alignment (e.g. Qwen3 <think>\n\n</think>\n\n in generation prompt)
            eos = tokenizer.eos_token or ""
            rendered = f"{prompt_prefix}{msgs[-1]['content']}{eos}"
        return {"text": rendered}

    train_ds = ds["train"].map(to_text, remove_columns=ds["train"].column_names)
    eval_ds = ds["eval"].map(to_text, remove_columns=ds["eval"].column_names)
    return train_ds, eval_ds


def prepare_dpo_dataset(
    dpo_path: pathlib.Path,
    tokenizer: Any,
    *,
    qwen3_mode: bool,
) -> Any:
    """Render ``data/dpo_pairs.jsonl`` into explicit prompt/chosen/rejected strings for ``DPOTrainer``."""
    from datasets import Dataset

    raw_rows = [
        json.loads(line)
        for line in dpo_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    formatted: List[Dict[str, str]] = []
    for row in raw_rows:
        prompt_msgs = row["prompt"]
        chosen_str = row["chosen"] if isinstance(row["chosen"], str) else row["chosen"][0]["content"]
        rejected_str = row["rejected"] if isinstance(row["rejected"], str) else row["rejected"][0]["content"]

        prompt_rendered = render_chat_prompt(
            tokenizer,
            prompt_msgs,
            add_generation_prompt=True,
            qwen3_mode=qwen3_mode,
        )
        full_chosen = render_chat_prompt(
            tokenizer,
            list(prompt_msgs) + [{"role": "assistant", "content": chosen_str}],
            add_generation_prompt=False,
            qwen3_mode=qwen3_mode,
        )
        full_rejected = render_chat_prompt(
            tokenizer,
            list(prompt_msgs) + [{"role": "assistant", "content": rejected_str}],
            add_generation_prompt=False,
            qwen3_mode=qwen3_mode,
        )
        chosen_completion = (
            full_chosen[len(prompt_rendered):]
            if full_chosen.startswith(prompt_rendered)
            else chosen_str + (tokenizer.eos_token or "")
        )
        rejected_completion = (
            full_rejected[len(prompt_rendered):]
            if full_rejected.startswith(prompt_rendered)
            else rejected_str + (tokenizer.eos_token or "")
        )
        formatted.append(
            {
                "prompt": prompt_rendered,
                "chosen": chosen_completion,
                "rejected": rejected_completion,
            }
        )
    return Dataset.from_list(formatted)


def run_stage1_sft(
    model: Any,
    tokenizer: Any,
    train_ds: Any,
    eval_ds: Any,
    args: argparse.Namespace,
    output_dir: pathlib.Path,
    use_bf16: bool,
    use_fp16: bool,
) -> Any:
    from peft import LoraConfig
    from trl import SFTConfig, SFTTrainer

    target_modules = (
        [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        if args.lora_target_modules
        else detect_lora_target_modules(model)
    )
    print(f"Detected LoRA target_modules: {target_modules}", flush=True)

    peft_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    sft_dir = output_dir / "sft_checkpoints"
    raw_cfg_kwargs: Dict[str, Any] = {
        "output_dir": str(sft_dir),
        "num_train_epochs": args.sft_epochs,
        "per_device_train_batch_size": args.batch_size,
        "per_device_eval_batch_size": args.batch_size,
        "gradient_accumulation_steps": args.grad_accum,
        "learning_rate": args.sft_lr,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.06,
        "weight_decay": 0.01,
        "logging_steps": 10,
        "eval_strategy": "epoch",
        "evaluation_strategy": "epoch",
        "save_strategy": "no",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "max_seq_length": args.max_seq_length,
        "max_length": args.max_seq_length,
        "dataset_text_field": "text",
        "packing": False,
        "report_to": "none",
        "seed": args.seed,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    sft_cfg = SFTConfig(**filter_supported_kwargs(SFTConfig.__init__, raw_cfg_kwargs))

    trainer_kwargs: Dict[str, Any] = {
        "model": model,
        "args": sft_cfg,
        "train_dataset": train_ds,
        "eval_dataset": eval_ds,
        "peft_config": peft_config,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    trainer = SFTTrainer(**filter_supported_kwargs(SFTTrainer.__init__, trainer_kwargs))
    trainer.train()

    adapter_dir = output_dir / "sft_lora_adapter"
    trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved Stage 1 LoRA SFT adapter -> {adapter_dir}", flush=True)
    return trainer.model


def run_stage2_dpo(
    sft_peft_model: Any,
    tokenizer: Any,
    dpo_ds: Any,
    args: argparse.Namespace,
    output_dir: pathlib.Path,
    use_bf16: bool,
    use_fp16: bool,
) -> Any:
    """Merge Stage 1 SFT adapter into base weights, then train a fresh DPO LoRA adapter.

    Merging Stage 1 first ensures ``DPOTrainer(..., ref_model=None, peft_config=...)``
    uses the SFT policy (not the raw pre-SFT base model!) as its implicit reference
    policy without allocating a second copy of the model in GPU VRAM.
    """
    from peft import LoraConfig
    from trl import DPOConfig, DPOTrainer

    print("Merging Stage 1 SFT adapter so pi_SFT acts as the zero-copy DPO reference model...", flush=True)
    sft_merged_model = sft_peft_model.merge_and_unload()

    target_modules = (
        [m.strip() for m in args.lora_target_modules.split(",") if m.strip()]
        if args.lora_target_modules
        else detect_lora_target_modules(sft_merged_model)
    )
    dpo_peft_config = LoraConfig(
        r=max(8, args.lora_r // 2),
        lora_alpha=max(16, args.lora_alpha // 2),
        lora_dropout=args.lora_dropout,
        target_modules=target_modules,
        bias="none",
        task_type="CAUSAL_LM",
    )

    dpo_dir = output_dir / "dpo_checkpoints"
    raw_dpo_kwargs: Dict[str, Any] = {
        "output_dir": str(dpo_dir),
        "num_train_epochs": args.dpo_epochs,
        "per_device_train_batch_size": max(1, args.batch_size // 2),
        "gradient_accumulation_steps": args.grad_accum * 2,
        "learning_rate": args.dpo_lr,
        "beta": args.dpo_beta,
        "lr_scheduler_type": "cosine",
        "warmup_ratio": 0.1,
        "logging_steps": 10,
        "save_strategy": "no",
        "bf16": use_bf16,
        "fp16": use_fp16,
        "max_length": args.max_seq_length,
        "max_prompt_length": min(768, args.max_seq_length - 160),
        "report_to": "none",
        "seed": args.seed,
        "gradient_checkpointing": args.gradient_checkpointing,
    }
    dpo_cfg = DPOConfig(**filter_supported_kwargs(DPOConfig.__init__, raw_dpo_kwargs))

    trainer_kwargs: Dict[str, Any] = {
        "model": sft_merged_model,
        "ref_model": None,
        "args": dpo_cfg,
        "train_dataset": dpo_ds,
        "peft_config": dpo_peft_config,
        "processing_class": tokenizer,
        "tokenizer": tokenizer,
    }
    dpo_trainer = DPOTrainer(**filter_supported_kwargs(DPOTrainer.__init__, trainer_kwargs))
    dpo_trainer.train()

    adapter_dir = output_dir / "dpo_lora_adapter"
    dpo_trainer.model.save_pretrained(str(adapter_dir))
    tokenizer.save_pretrained(str(adapter_dir))
    print(f"Saved Stage 2 LoRA DPO adapter -> {adapter_dir}", flush=True)
    return dpo_trainer.model


def export_to_webgpu_q4f16_onnx(
    merged_hf_dir: pathlib.Path,
    webgpu_dir: pathlib.Path,
    scratch_dir: pathlib.Path,
    *,
    block_size: int = 32,
    trust_remote_code: bool = False,
) -> Dict[str, Any]:
    """Export merged HF checkpoint to Transformers.js v4 WebGPU ``onnx/model_q4f16.onnx``."""
    import onnx

    raw_onnx_dir = scratch_dir / "onnx_fp32"
    q4_temp_dir = scratch_dir / "onnx_q4"
    for d in (raw_onnx_dir, q4_temp_dir):
        if d.exists():
            shutil.rmtree(d)
        d.mkdir(parents=True, exist_ok=True)

    env = os.environ.copy()
    env["TMPDIR"] = str(scratch_dir)

    # Step 1: optimum-cli export onnx --task text-generation-with-past
    optimum_bin = shutil.which("optimum-cli")
    cmd = [
        optimum_bin or sys.executable,
    ]
    if optimum_bin:
        cmd.extend(
            [
                "export",
                "onnx",
                "--model",
                str(merged_hf_dir),
                "--task",
                "text-generation-with-past",
                "--opset",
                "17",
            ]
        )
        if trust_remote_code:
            cmd.append("--trust-remote-code")
        cmd.append(str(raw_onnx_dir))
        print(f"Running ONNX export: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, env=env, check=False)
        if res.returncode != 0:
            print("optimum-cli returned non-zero; falling back to optimum.exporters.onnx.main_export...", flush=True)
            optimum_bin = None

    if not optimum_bin:
        from optimum.exporters.onnx import main_export

        export_kwargs = filter_supported_kwargs(
            main_export,
            {
                "model_name_or_path": str(merged_hf_dir),
                "output": raw_onnx_dir,
                "task": "text-generation-with-past",
                "opset": 17,
                "trust_remote_code": trust_remote_code,
            },
        )
        main_export(**export_kwargs)

    fp32_onnx_path = raw_onnx_dir / "model.onnx"
    if not fp32_onnx_path.exists():
        candidates = sorted(raw_onnx_dir.glob("*.onnx"))
        if not candidates:
            raise FileNotFoundError(f"No .onnx file produced inside {raw_onnx_dir}")
        fp32_onnx_path = candidates[0]

    # Step 2: 4-bit block quantization via MatMulNBitsQuantizer(block_size=32, is_symmetric=True)
    try:
        from onnxruntime.quantization.matmul_nbits_quantizer import MatMulNBitsQuantizer
    except ImportError:
        from onnxruntime.quantization.matmul_4bits_quantizer import (  # type: ignore[no-redef]
            MatMul4BitsQuantizer as MatMulNBitsQuantizer,
        )

    print(
        f"Quantizing MatMul weights to 4-bit (block_size={block_size}, is_symmetric=True)...",
        flush=True,
    )
    q_kwargs = filter_supported_kwargs(
        MatMulNBitsQuantizer.__init__,
        {
            "model": str(fp32_onnx_path),
            "bits": 4,
            "block_size": block_size,
            "is_symmetric": True,
            "accuracy_level": 4,
        },
    )
    quantizer = MatMulNBitsQuantizer(**q_kwargs)
    quantizer.process()

    q4_model_path = q4_temp_dir / "model_q4.onnx"
    quantizer.model.save_model_to_file(str(q4_model_path), use_external_data_format=True)

    # Step 3: Cast remaining FP32 weights & activations to FP16 while preserving MatMulNBits ops
    print("Casting non-quantized weights and activations to FP16 for WebGPU q4f16...", flush=True)
    q4_proto = onnx.load(str(q4_model_path), load_external_data=True)
    q4f16_proto = _cast_onnx_to_fp16_preserving_nbits(q4_proto)

    onnx_subdir = webgpu_dir / "onnx"
    onnx_subdir.mkdir(parents=True, exist_ok=True)
    out_onnx = onnx_subdir / "model_q4f16.onnx"
    out_data = onnx_subdir / "model_q4f16.onnx_data"

    # Always unlink existing target files first: onnx.save_model appends to existing external data files!
    for existing in (out_onnx, out_data):
        if existing.exists():
            existing.unlink()

    onnx.save_model(
        q4f16_proto,
        str(out_onnx),
        save_as_external_data=True,
        all_tensors_to_one_file=True,
        location="model_q4f16.onnx_data",
        size_threshold=0,
        convert_attribute=False,
    )

    if not out_data.exists():
        # Ensure .onnx_data exists even if all tensors fell below threshold on a tiny test model.
        out_data.write_bytes(b"")

    # Inspect final ONNX graph inputs to detect exact KV-cache tensor precision (float16 vs float32)
    graph_meta = onnx.load(str(out_onnx), load_external_data=False)
    kv_dtype = "float16"
    for inp in graph_meta.graph.input:
        if "past" in inp.name:
            elem_type = inp.type.tensor_type.elem_type
            if elem_type == onnx.TensorProto.FLOAT:
                kv_dtype = "float32"
            elif elem_type == onnx.TensorProto.FLOAT16:
                kv_dtype = "float16"
            break

    # Step 4: Copy tokenizer, config, generation_config, and chat_template to repo root
    for fname in TOKENIZER_ROOT_FILES:
        src = merged_hf_dir / fname
        if not src.exists():
            src = raw_onnx_dir / fname
        if src.exists():
            shutil.copy2(src, webgpu_dir / fname)

    # Keep chat_template.jinja and tokenizer_config.json["chat_template"] 100% synchronized
    tok_cfg_path = webgpu_dir / "tokenizer_config.json"
    jinja_path = webgpu_dir / "chat_template.jinja"
    if tok_cfg_path.exists():
        tok_cfg = json.loads(tok_cfg_path.read_text(encoding="utf-8"))
        if jinja_path.exists():
            tok_cfg["chat_template"] = jinja_path.read_text(encoding="utf-8")
            tok_cfg_path.write_text(json.dumps(tok_cfg, indent=2) + "\n", encoding="utf-8")
        elif isinstance(tok_cfg.get("chat_template"), str):
            jinja_path.write_text(tok_cfg["chat_template"], encoding="utf-8")

    # Inject transformers.js_config into root config.json so Transformers.js v4 resolves
    # onnx/model_q4f16.onnx + onnx/model_q4f16.onnx_data and matches KV-cache dtype on WebGPU.
    cfg_path = webgpu_dir / "config.json"
    cfg_data = json.loads(cfg_path.read_text(encoding="utf-8"))
    tjs_cfg = cfg_data.get("transformers.js_config", {})
    tjs_cfg["dtype"] = "q4f16"
    tjs_cfg["kv_cache_dtype"] = {
        "q4f16": kv_dtype,
        "fp16": "float16",
    }
    tjs_cfg["use_external_data_format"] = {
        "model_q4f16.onnx": bool(out_data.stat().st_size > 0),
    }
    cfg_data["transformers.js_config"] = tjs_cfg
    cfg_path.write_text(json.dumps(cfg_data, indent=2) + "\n", encoding="utf-8")

    # Clean up temporary intermediate ONNX folders inside scratch_dir
    for d in (raw_onnx_dir, q4_temp_dir):
        if d.exists():
            shutil.rmtree(d, ignore_errors=True)

    onnx_mb = out_onnx.stat().st_size / (1024 * 1024)
    data_mb = out_data.stat().st_size / (1024 * 1024)
    print(
        f"Exported WebGPU q4f16 package:\n"
        f"  - {out_onnx} ({onnx_mb:.2f} MB)\n"
        f"  - {out_data} ({data_mb:.2f} MB)\n"
        f"  - Total download footprint: {onnx_mb + data_mb:.2f} MB (kv_cache_dtype={kv_dtype})",
        flush=True,
    )
    return {
        "onnx_path": str(out_onnx),
        "onnx_data_path": str(out_data),
        "onnx_size_mb": round(onnx_mb, 2),
        "onnx_data_size_mb": round(data_mb, 2),
        "total_size_mb": round(onnx_mb + data_mb, 2),
        "kv_cache_dtype": kv_dtype,
    }


def _cast_onnx_to_fp16_preserving_nbits(model_proto: Any) -> Any:
    """Convert FP32 tensors/activations to FP16 while protecting ``MatMulNBits`` custom nodes."""
    try:
        from onnxruntime.transformers.float16 import convert_float_to_float16 as ort_f16

        sig = inspect.signature(ort_f16)
        kwargs: Dict[str, Any] = {
            "keep_io_types": False,
            "disable_shape_infer": True,
        }
        if "op_block_list" in sig.parameters:
            from onnxruntime.transformers.float16 import DEFAULT_OP_BLOCK_LIST

            kwargs["op_block_list"] = list(DEFAULT_OP_BLOCK_LIST) + ["MatMulNBits"]
        return ort_f16(model_proto, **filter_supported_kwargs(ort_f16, kwargs))
    except Exception as exc:
        print(f"onnxruntime.transformers.float16 fallback ({exc}); trying onnxconverter_common...", flush=True)
        from onnxconverter_common import float16 as occ_f16

        block_list = list(getattr(occ_f16, "DEFAULT_OP_BLOCK_LIST", [])) + ["MatMulNBits"]
        return occ_f16.convert_float_to_float16(
            model_proto,
            keep_io_types=False,
            disable_shape_infer=True,
            op_block_list=block_list,
        )


def verify_onnx_generation(
    webgpu_dir: pathlib.Path,
    facts_path: pathlib.Path,
    *,
    qwen3_mode: bool,
    max_steps: int = 32,
) -> str:
    """Smoke-test ``onnx/model_q4f16.onnx`` with ``onnxruntime`` greedy decoding."""
    import numpy as np
    import onnxruntime as ort
    from transformers import AutoTokenizer

    onnx_path = webgpu_dir / "onnx" / "model_q4f16.onnx"
    cfg = json.loads((webgpu_dir / "config.json").read_text(encoding="utf-8"))
    tok = AutoTokenizer.from_pretrained(str(webgpu_dir), trust_remote_code=True)
    facts = json.loads(facts_path.read_text(encoding="utf-8"))

    messages = [
        {"role": "system", "content": facts["system_prompts"]["live_worker"]},
        {"role": "user", "content": "Where does Shawn Mittal work and where does he live?"},
    ]
    prompt_str = render_chat_prompt(tok, messages, add_generation_prompt=True, qwen3_mode=qwen3_mode)
    enc = tok(prompt_str, return_tensors="np")

    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    inputs_meta = {inp.name: inp for inp in sess.get_inputs()}
    outputs_names = [out.name for out in sess.get_outputs()]

    num_kv_heads = int(
        cfg.get("num_key_value_heads")
        or cfg.get("num_attention_heads")
        or 8
    )
    num_heads = int(cfg.get("num_attention_heads") or num_kv_heads)
    hidden_size = int(cfg.get("hidden_size") or 1024)
    head_dim = int(cfg.get("head_dim") or (hidden_size // num_heads))

    input_ids = enc["input_ids"].astype(np.int64)
    seq_len = input_ids.shape[1]
    past_len = 0
    generated: List[int] = []

    kv_cache: Dict[str, Any] = {}
    for name, meta in inputs_meta.items():
        if name in ("input_ids", "attention_mask", "position_ids"):
            continue
        np_dtype = np.float16 if "float16" in meta.type else np.float32
        shape = []
        for idx, dim in enumerate(meta.shape):
            if isinstance(dim, int) and dim > 0:
                shape.append(dim)
            elif idx == 0:
                shape.append(1)
            elif "conv" in name and idx == 1:
                shape.append(hidden_size)
            elif idx == 1:
                shape.append(num_kv_heads)
            elif "seq" in str(dim).lower() or "past" in str(dim).lower() or idx == 2:
                shape.append(0)
            else:
                shape.append(head_dim)
        kv_cache[name] = np.zeros(shape, dtype=np_dtype)

    eos_id = tok.eos_token_id
    for _ in range(max_steps):
        total_len = past_len + input_ids.shape[1]
        feed: Dict[str, Any] = {"input_ids": input_ids}
        if "attention_mask" in inputs_meta:
            feed["attention_mask"] = np.ones((1, total_len), dtype=np.int64)
        if "position_ids" in inputs_meta:
            feed["position_ids"] = np.arange(past_len, total_len, dtype=np.int64).reshape(1, -1)
        feed.update(kv_cache)

        raw_outs = sess.run(outputs_names, feed)
        out_map = dict(zip(outputs_names, raw_outs))
        logits = out_map["logits"]
        next_token = int(np.argmax(logits[0, -1, :]))
        if eos_id is not None and next_token == eos_id:
            break
        generated.append(next_token)

        # Update KV / conv cache tensors for next autoregressive step
        for in_name in list(kv_cache.keys()):
            present_name = in_name.replace("past_key_values", "present").replace("past_", "present_")
            if present_name in out_map:
                kv_cache[in_name] = out_map[present_name]

        past_len = total_len
        input_ids = np.array([[next_token]], dtype=np.int64)

    decoded = tok.decode(generated, skip_special_tokens=True).strip()
    print(f"[ONNX Runtime Smoke Test] Prompt -> 'Where does Shawn Mittal work and where does he live?'", flush=True)
    print(f"[ONNX Runtime Smoke Test] Output -> {decoded!r}", flush=True)
    if not decoded:
        raise RuntimeError("ONNX Runtime smoke test generated empty output!")
    return decoded


def write_model_card(
    webgpu_dir: pathlib.Path,
    *,
    repo_id: str,
    base_model_id: str,
    ran_dpo: bool,
    before_eval: Optional[Dict[str, Any]],
    after_eval: Dict[str, Any],
    onnx_stats: Dict[str, Any],
) -> None:
    am = after_eval["metrics"]
    bm = before_eval["metrics"] if before_eval else None

    bm_fact = f"{bm['factual_recall_pct']:.1f}%" if bm else "N/A"
    bm_abst = f"{bm['abstention_accuracy_pct']:.1f}%" if bm else "N/A"
    bm_cf = f"{bm['counterfactual_faithfulness_pct']:.1f}%" if bm else "N/A"
    bm_fmt = f"{bm['plain_text_format_pct']:.1f}%" if bm else "N/A"

    eval_table_lines = [
        "| Metric | Before Fine-Tune | After Fine-Tune |",
        "| --- | ---: | ---: |",
        f"| Factual Concept Recall | {bm_fact} | **{am['factual_recall_pct']:.1f}%** |",
        f"| Abstention Accuracy | {bm_abst} | **{am['abstention_accuracy_pct']:.1f}%** |",
        f"| Counterfactual Faithfulness | {bm_cf} | **{am['counterfactual_faithfulness_pct']:.1f}%** |",
        f"| Plain-Text Format Compliance | {bm_fmt} | **{am['plain_text_format_pct']:.1f}%** |",
    ]

    alignment_desc = "LoRA SFT + DPO" if ran_dpo else "LoRA SFT"
    card = f"""---
library_name: transformers.js
pipeline_tag: text-generation
base_model: {base_model_id}
tags:
  - onnx
  - webgpu
  - transformers.js
  - q4f16
  - grounded-qa
---

# {repo_id}

Context-grounded, strict-abstention browser assistant ({alignment_desc}) exported to **ONNX `q4f16`** (`MatMulNBits` 4-bit symmetric `block_size=32` + FP16 activations/KV-cache, **{onnx_stats.get('total_size_mb', '?')} MB** total) for client-side WebGPU execution via `@huggingface/transformers@4.3.2` on [shawnmittal.com](https://shawnmittal.com).

## Evaluation (`data/eval_suite.jsonl`, n={am['num_examples']})

{chr(10).join(eval_table_lines)}

## Browser Usage (`@huggingface/transformers@4.3.2`)

```javascript
import {{ pipeline }} from 'https://cdn.jsdelivr.net/npm/@huggingface/transformers@4.3.2';

const generator = await pipeline('text-generation', '{repo_id}', {{
    dtype: 'q4f16',
    device: 'webgpu',
}});
```
"""
    (webgpu_dir / "README.md").write_text(card, encoding="utf-8")


def push_webgpu_repo_to_hub(
    webgpu_dir: pathlib.Path,
    repo_id: str,
    *,
    private: bool = False,
    hf_token: Optional[str] = None,
) -> str:
    """Upload ``webgpu_dir`` to Hugging Face Hub and return the exact commit SHA."""
    from huggingface_hub import HfApi

    api = HfApi(token=hf_token or os.environ.get("HF_TOKEN"))
    api.create_repo(repo_id=repo_id, repo_type="model", private=private, exist_ok=True)
    commit_info = api.upload_folder(
        repo_id=repo_id,
        repo_type="model",
        folder_path=str(webgpu_dir),
        commit_message="Upload fine-tuned Transformers.js v4 WebGPU ONNX (q4f16) model",
    )
    oid = getattr(commit_info, "oid", None)
    if not oid:
        repo_info = api.model_info(repo_id=repo_id)
        oid = repo_info.sha
    return str(oid)


def print_worker_snippet(repo_id: str, revision_sha: str) -> None:
    log_banner("PASTE INTO static/js/llm-worker.js")
    print(
        f"""const MODEL_ID = '{repo_id}';
const MODEL_REVISION = '{revision_sha}';

// Inside load():
generator = await pipeline('text-generation', MODEL_ID, {{
    revision: MODEL_REVISION,
    dtype: 'q4f16',
    device: 'webgpu',
    progress_callback: (p) => {{
        if (p.status === 'progress' && p.file.endsWith('.onnx_data')) {{
            self.postMessage({{ type: 'progress', loaded: p.loaded, total: p.total }});
        }}
    }},
}});""",
        flush=True,
    )


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    base_dir = pathlib.Path(__file__).resolve().parent
    default_scratch = pathlib.Path(
        os.environ.get("TMPDIR", str(pathlib.Path.home() / ".cache" / "finetune-scratch"))
    )

    parser = argparse.ArgumentParser(
        description="Fine-tune and export a WebGPU q4f16 ONNX model for shawnmittal.com.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--preset",
        choices=sorted(MODEL_PRESETS.keys()),
        default="lfm2.5-350m",
        help="Named small-LM preset (lfm2.5-350m recommended for universal WebGPU; gemma3-1b for 1B accuracy).",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default=None,
        help="Arbitrary Hugging Face model ID or local path (overrides --preset).",
    )
    parser.add_argument(
        "--data-dir",
        type=pathlib.Path,
        default=base_dir / "data",
        help="Directory containing sft_train.jsonl, sft_eval.jsonl, eval_suite.jsonl, and dpo_pairs.jsonl.",
    )
    parser.add_argument(
        "--facts",
        type=pathlib.Path,
        default=base_dir / "facts.json",
        help="Path to facts.json.",
    )
    parser.add_argument(
        "--output-dir",
        type=pathlib.Path,
        default=base_dir / "outputs" / "run",
        help="Directory for adapters, merged HF checkpoint, eval reports, and webgpu_onnx package.",
    )
    parser.add_argument(
        "--scratch-dir",
        type=pathlib.Path,
        default=default_scratch,
        help="Temporary scratch directory for intermediate ONNX exports (never defaults to /tmp).",
    )

    # Stage 1 SFT hyperparameters
    parser.add_argument("--sft-epochs", type=float, default=3.0, help="Number of LoRA SFT epochs.")
    parser.add_argument("--sft-lr", type=float, default=2e-4, help="Peak learning rate for LoRA SFT.")
    parser.add_argument("--batch-size", type=int, default=4, help="Per-device training micro-batch size.")
    parser.add_argument("--grad-accum", type=int, default=4, help="Gradient accumulation steps.")
    parser.add_argument("--max-seq-length", type=int, default=1024, help="Maximum tokenized sequence length.")
    parser.add_argument("--lora-r", type=int, default=16, help="LoRA rank r.")
    parser.add_argument("--lora-alpha", type=int, default=32, help="LoRA scaling alpha.")
    parser.add_argument("--lora-dropout", type=float, default=0.05, help="LoRA dropout probability.")
    parser.add_argument(
        "--lora-target-modules",
        type=str,
        default=None,
        help="Optional comma-separated LoRA target module names (default: auto-detect all Linear projections).",
    )
    parser.add_argument(
        "--gradient-checkpointing",
        action="store_true",
        help="Enable gradient checkpointing for lower VRAM usage on 1B+ models.",
    )

    # Stage 2 DPO hyperparameters
    parser.add_argument("--run-dpo", action="store_true", help="Run Stage 2 DPO alignment on data/dpo_pairs.jsonl.")
    parser.add_argument("--dpo-epochs", type=float, default=1.0, help="Number of DPO epochs.")
    parser.add_argument("--dpo-lr", type=float, default=5e-6, help="Peak learning rate for DPO.")
    parser.add_argument("--dpo-beta", type=float, default=0.1, help="KL regularization beta for DPO.")

    # Eval & ONNX export options
    parser.add_argument("--skip-baseline-eval", action="store_true", help="Skip pre-training baseline eval.")
    parser.add_argument("--skip-onnx-export", action="store_true", help="Skip Stage 4 ONNX q4f16 export.")
    parser.add_argument("--skip-onnx-verify", action="store_true", help="Skip ONNX Runtime greedy-decode verification.")
    parser.add_argument("--quant-block-size", type=int, default=32, help="MatMulNBits block_size (default: 32).")
    parser.add_argument("--trust-remote-code", action="store_true", help="Enable trust_remote_code when loading HF models.")

    # Stage 5 Hub upload options
    parser.add_argument(
        "--push-to-hub",
        type=str,
        default=None,
        metavar="HF_REPO_ID",
        help="Optional Hugging Face Hub repo ID (e.g. 'shawnmittal/shawn-web-qwen3-0.6b-onnx').",
    )
    parser.add_argument("--private-hub", action="store_true", help="Create private HF Hub repo (note: public needed for browser fetches).")
    parser.add_argument("--hf-token", type=str, default=None, help="Optional HF token (defaults to HF_TOKEN env var / cached login).")
    parser.add_argument("--seed", type=int, default=42, help="Random seed.")
    return parser.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)

    base_model_id = args.base_model or MODEL_PRESETS[args.preset]
    trust_remote_code = bool(args.trust_remote_code or "liquidai/" in base_model_id.lower())

    args.scratch_dir.mkdir(parents=True, exist_ok=True)
    os.environ["TMPDIR"] = str(args.scratch_dir)
    args.output_dir.mkdir(parents=True, exist_ok=True)

    # Ensure dataset files exist
    sft_train_path = args.data_dir / "sft_train.jsonl"
    sft_eval_path = args.data_dir / "sft_eval.jsonl"
    eval_suite_path = args.data_dir / "eval_suite.jsonl"
    dpo_pairs_path = args.data_dir / "dpo_pairs.jsonl"
    for req in (sft_train_path, sft_eval_path, eval_suite_path, dpo_pairs_path):
        if not req.exists():
            raise FileNotFoundError(
                f"Missing {req}. Run `python3 finetune/build_dataset.py` first!"
            )

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, set_seed

    set_seed(args.seed)
    torch_dtype, use_bf16, use_fp16 = detect_precision(base_model_id)

    log_banner(f"LOADING BASE MODEL: {base_model_id} (dtype={torch_dtype})")
    tokenizer = AutoTokenizer.from_pretrained(base_model_id, trust_remote_code=trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right"

    qwen3_mode = is_qwen3_model(base_model_id, tokenizer)
    if qwen3_mode:
        patched = patch_qwen3_chat_template_no_think(tokenizer)
        print(f"Qwen3 detected -> disabled default <think> reasoning (template_patched={patched})", flush=True)

    model_load_kwargs: Dict[str, Any] = {
        "torch_dtype": torch_dtype,
        "trust_remote_code": trust_remote_code,
    }
    if torch.cuda.is_available():
        model_load_kwargs["device_map"] = "auto"
    if "gemma-3" in base_model_id.lower() or "gemma3" in base_model_id.lower():
        model_load_kwargs["attn_implementation"] = "eager"

    model = AutoModelForCausalLM.from_pretrained(base_model_id, **model_load_kwargs)
    model.config.use_cache = False

    # Stage 0: Pre-training baseline evaluation
    before_eval: Optional[Dict[str, Any]] = None
    if not args.skip_baseline_eval:
        log_banner("STAGE 0: BASELINE EVALUATION (BEFORE FINE-TUNING)")
        before_eval = evaluate_model(
            model,
            tokenizer,
            eval_suite_path,
            qwen3_mode=qwen3_mode,
            label="before_finetune",
        )
        (args.output_dir / "eval_before.json").write_text(
            json.dumps(before_eval, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    # Stage 1: LoRA SFT
    log_banner("STAGE 1: CONTEXT-GROUNDED LoRA SFT")
    train_ds, eval_ds = prepare_sft_datasets(
        sft_train_path,
        sft_eval_path,
        tokenizer,
        qwen3_mode=qwen3_mode,
    )
    peft_model = run_stage1_sft(
        model,
        tokenizer,
        train_ds,
        eval_ds,
        args,
        args.output_dir,
        use_bf16,
        use_fp16,
    )

    # Stage 2: Optional DPO preference alignment
    if args.run_dpo:
        log_banner("STAGE 2: LoRA DPO ALIGNMENT (data/dpo_pairs.jsonl)")
        dpo_ds = prepare_dpo_dataset(dpo_pairs_path, tokenizer, qwen3_mode=qwen3_mode)
        peft_model = run_stage2_dpo(
            peft_model,
            tokenizer,
            dpo_ds,
            args,
            args.output_dir,
            use_bf16,
            use_fp16,
        )

    # Stage 3: Merge adapter, save merged HF checkpoint, and run post-training eval
    log_banner("STAGE 3: MERGE ADAPTER & RUN AUTOMATED EVAL SUITE")
    merged_model = peft_model.merge_and_unload()
    merged_model.config.use_cache = True

    merged_hf_dir = args.output_dir / "merged_hf"
    merged_hf_dir.mkdir(parents=True, exist_ok=True)
    merged_model.save_pretrained(str(merged_hf_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(merged_hf_dir))
    print(f"Saved merged Hugging Face checkpoint -> {merged_hf_dir}", flush=True)

    after_eval = evaluate_model(
        merged_model,
        tokenizer,
        eval_suite_path,
        qwen3_mode=qwen3_mode,
        label="after_finetune",
    )
    (args.output_dir / "eval_after.json").write_text(
        json.dumps(after_eval, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    print_before_after_table(before_eval, after_eval)

    # Free GPU memory prior to ONNX tracing/quantization
    del merged_model
    del peft_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    # Stage 4: Export to ONNX q4f16 for Transformers.js v4 WebGPU
    webgpu_dir = args.output_dir / "webgpu_onnx"
    onnx_stats: Dict[str, Any] = {}
    if not args.skip_onnx_export:
        log_banner("STAGE 4: EXPORT TO TRANSFORMERS.JS V4 WEBGPU ONNX (q4f16)")
        onnx_stats = export_to_webgpu_q4f16_onnx(
            merged_hf_dir,
            webgpu_dir,
            args.scratch_dir,
            block_size=args.quant_block_size,
            trust_remote_code=trust_remote_code,
        )
        if not args.skip_onnx_verify:
            verify_onnx_generation(
                webgpu_dir,
                args.facts,
                qwen3_mode=qwen3_mode,
            )

        repo_label = args.push_to_hub or f"shawnmittal/{args.preset}-shawn-web-q4f16-onnx"
        write_model_card(
            webgpu_dir,
            repo_id=repo_label,
            base_model_id=base_model_id,
            ran_dpo=args.run_dpo,
            before_eval=before_eval,
            after_eval=after_eval,
            onnx_stats=onnx_stats,
        )

    # Stage 5: Optional Push to Hugging Face Hub
    if args.push_to_hub:
        if args.skip_onnx_export:
            raise ValueError("Cannot --push-to-hub when --skip-onnx-export is set.")
        log_banner(f"STAGE 5: PUSHING WEBGPU REPO TO HUGGING FACE HUB ({args.push_to_hub})")
        commit_sha = push_webgpu_repo_to_hub(
            webgpu_dir,
            args.push_to_hub,
            private=args.private_hub,
            hf_token=args.hf_token,
        )
        print(f"Uploaded successfully! Commit SHA: {commit_sha}", flush=True)
        print_worker_snippet(args.push_to_hub, commit_sha)

    return 0


if __name__ == "__main__":
    sys.exit(main())
