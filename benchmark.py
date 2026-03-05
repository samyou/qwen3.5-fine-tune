#!/usr/bin/env python3
"""Benchmark Qwen3.5 before and after LoRA fine-tuning.

Compares the base model against the fine-tuned version on:
  1. Perplexity on a held-out evaluation set
  2. Side-by-side generation quality on test prompts
  3. Inference speed (tokens/sec)
"""

import argparse
import json
import logging
import math
import os
import time
from pathlib import Path

import torch
from datasets import load_dataset
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)

DEFAULT_PROMPTS = [
    "Explain quantum computing in simple terms.",
    "Write a short Python function that reverses a linked list.",
    "What are the main differences between TCP and UDP?",
    "Summarize the plot of Romeo and Juliet in three sentences.",
    "How does photosynthesis work?",
]


def detect_device() -> str:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


def load_base_model(model_name: str, max_seq_length: int, device: str):
    log.info("Loading base model: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name, model_max_length=max_seq_length, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        trust_remote_code=True,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    return model, tokenizer


def load_finetuned_model(
    model_name: str, adapter_path: str, max_seq_length: int, device: str
):
    log.info("Loading fine-tuned model from: %s", adapter_path)
    tokenizer = AutoTokenizer.from_pretrained(
        adapter_path, model_max_length=max_seq_length, trust_remote_code=True
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        model_name,
        dtype=torch.float32,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, tokenizer


# ── Perplexity ──────────────────────────────────────────────────────────────


def compute_perplexity(
    model, tokenizer, texts: list[str], max_length: int, device: str
) -> float:
    """Average per-token perplexity over a list of text samples."""
    total_loss = 0.0
    total_tokens = 0

    for text in texts:
        encodings = tokenizer(
            text, return_tensors="pt", truncation=True, max_length=max_length
        ).to(device)
        input_ids = encodings["input_ids"]
        if input_ids.shape[1] < 2:
            continue

        with torch.no_grad():
            outputs = model(input_ids=input_ids, labels=input_ids)
        n_tokens = input_ids.shape[1] - 1
        total_loss += outputs.loss.item() * n_tokens
        total_tokens += n_tokens

    if total_tokens == 0:
        return float("inf")
    return math.exp(total_loss / total_tokens)


# ── Generation ──────────────────────────────────────────────────────────────


def generate_response(
    model, tokenizer, prompt: str, device: str, max_new_tokens: int = 256
) -> tuple[str, float, int]:
    """Returns (response_text, elapsed_seconds, generated_token_count)."""
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=True
    )
    inputs = tokenizer(text, return_tensors="pt").to(device)
    input_len = inputs["input_ids"].shape[1]

    t0 = time.perf_counter()
    with torch.no_grad():
        output_ids = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    elapsed = time.perf_counter() - t0

    new_tokens = output_ids.shape[1] - input_len
    response = tokenizer.decode(output_ids[0][input_len:], skip_special_tokens=True)
    return response, elapsed, new_tokens


# ── Eval dataset ────────────────────────────────────────────────────────────


def load_eval_texts(
    dataset_path: str, split: str, n_samples: int, tokenizer
) -> list[str]:
    """Load dataset and return formatted text samples for perplexity eval."""
    log.info("Loading eval dataset: %s (up to %d samples)", dataset_path, n_samples)

    if dataset_path.startswith("http://") or dataset_path.startswith("https://"):
        ds = load_dataset("json", data_files={"train": dataset_path}, split="train")
    elif Path(dataset_path).exists():
        ext = Path(dataset_path).suffix.lstrip(".")
        fmt = {"jsonl": "json"}.get(ext, ext)
        ds = load_dataset(fmt, data_files={"train": dataset_path}, split="train")
    else:
        ds = load_dataset(dataset_path, split=split)

    total = len(ds)
    eval_start = max(0, total - n_samples)
    ds = ds.select(range(eval_start, total))

    texts = []
    for row in ds:
        if "text" in row:
            texts.append(row["text"])
        elif "instruction" in row:
            content = row["instruction"]
            if row.get("input"):
                content += "\n\n" + row["input"]
            msgs = [
                {"role": "user", "content": content},
                {"role": "assistant", "content": row.get("output", "")},
            ]
            texts.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            )
        elif "messages" in row:
            texts.append(
                tokenizer.apply_chat_template(
                    row["messages"], tokenize=False, add_generation_prompt=False
                )
            )
        elif "question" in row and "answer" in row:
            msgs = [
                {"role": "user", "content": row["question"]},
                {"role": "assistant", "content": row["answer"]},
            ]
            texts.append(
                tokenizer.apply_chat_template(
                    msgs, tokenize=False, add_generation_prompt=False
                )
            )

    log.info("Loaded %d eval samples (from tail of dataset)", len(texts))
    return texts


# ── Pretty printing ─────────────────────────────────────────────────────────

SEP = "─" * 72


def print_header(title: str):
    print(f"\n{'═' * 72}")
    print(f"  {title}")
    print(f"{'═' * 72}")


def print_comparison(prompt: str, base_resp: str, ft_resp: str):
    print(f"\n{SEP}")
    print(f"PROMPT: {prompt}")
    print(SEP)
    print(f"[BASE MODEL]\n{base_resp.strip()}")
    print()
    print(f"[FINE-TUNED]\n{ft_resp.strip()}")
    print(SEP)


# ── Main ────────────────────────────────────────────────────────────────────


def parse_args():
    p = argparse.ArgumentParser(
        description="Benchmark Qwen3.5 before/after LoRA fine-tuning",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument(
        "--model", default="Qwen/Qwen3.5-0.8B", help="Base model name on HuggingFace"
    )
    p.add_argument(
        "--adapter-path",
        default="outputs/final_lora",
        help="Path to saved LoRA adapters",
    )
    p.add_argument(
        "--max-seq-length", type=int, default=512, help="Max sequence length"
    )

    OIG_DATASET = (
        "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
    )
    p.add_argument(
        "--dataset",
        default=OIG_DATASET,
        help="Eval dataset (uses tail samples not seen during default training)",
    )
    p.add_argument("--dataset-split", default="train")
    p.add_argument(
        "--eval-samples",
        type=int,
        default=100,
        help="Number of samples for perplexity eval",
    )

    p.add_argument(
        "--prompts",
        nargs="*",
        default=None,
        help="Custom prompts for generation comparison (default: built-in set)",
    )
    p.add_argument(
        "--prompts-file",
        default=None,
        help="JSON file with a list of prompt strings",
    )
    p.add_argument(
        "--max-new-tokens",
        type=int,
        default=256,
        help="Max tokens to generate per prompt",
    )

    p.add_argument(
        "--skip-perplexity", action="store_true", help="Skip perplexity evaluation"
    )
    p.add_argument(
        "--skip-generation", action="store_true", help="Skip generation comparison"
    )
    p.add_argument("--force-cpu", action="store_true", help="Force CPU")
    p.add_argument(
        "--output-json",
        default=None,
        help="Save results to a JSON file",
    )
    return p.parse_args()


def main():
    args = parse_args()
    device = "cpu" if args.force_cpu else detect_device()
    log.info("Device: %s", device)

    if device == "mps":
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

    prompts = args.prompts or DEFAULT_PROMPTS
    if args.prompts_file:
        prompts = json.loads(Path(args.prompts_file).read_text())

    results: dict = {
        "model": args.model,
        "adapter_path": args.adapter_path,
        "device": device,
        "perplexity": {},
        "generation": [],
    }

    # ── Load models ─────────────────────────────────────────────────────

    base_model, base_tok = load_base_model(
        args.model, args.max_seq_length, device
    )
    ft_model, ft_tok = load_finetuned_model(
        args.model, args.adapter_path, args.max_seq_length, device
    )

    # ── Perplexity ──────────────────────────────────────────────────────

    if not args.skip_perplexity:
        print_header("PERPLEXITY EVALUATION")
        eval_texts = load_eval_texts(
            args.dataset, args.dataset_split, args.eval_samples, base_tok
        )

        log.info("Computing base model perplexity...")
        base_ppl = compute_perplexity(
            base_model, base_tok, eval_texts, args.max_seq_length, device
        )
        log.info("Computing fine-tuned model perplexity...")
        ft_ppl = compute_perplexity(
            ft_model, ft_tok, eval_texts, args.max_seq_length, device
        )

        delta = base_ppl - ft_ppl
        pct = (delta / base_ppl) * 100 if base_ppl != float("inf") else 0

        results["perplexity"] = {
            "base": round(base_ppl, 2),
            "fine_tuned": round(ft_ppl, 2),
            "improvement": round(delta, 2),
            "improvement_pct": round(pct, 1),
        }

        print(f"\n  {'Metric':<25} {'Base':>12} {'Fine-tuned':>12} {'Δ':>12}")
        print(f"  {'─' * 61}")
        print(
            f"  {'Perplexity':<25} {base_ppl:>12.2f} {ft_ppl:>12.2f} "
            f"{delta:>+12.2f} ({pct:+.1f}%)"
        )

    # ── Generation comparison ───────────────────────────────────────────

    if not args.skip_generation:
        print_header("GENERATION COMPARISON")

        base_speeds: list[float] = []
        ft_speeds: list[float] = []

        for prompt in prompts:
            base_resp, base_t, base_n = generate_response(
                base_model, base_tok, prompt, device, args.max_new_tokens
            )
            ft_resp, ft_t, ft_n = generate_response(
                ft_model, ft_tok, prompt, device, args.max_new_tokens
            )

            base_tps = base_n / base_t if base_t > 0 else 0
            ft_tps = ft_n / ft_t if ft_t > 0 else 0
            base_speeds.append(base_tps)
            ft_speeds.append(ft_tps)

            print_comparison(prompt, base_resp, ft_resp)
            print(
                f"  Speed — Base: {base_tps:.1f} tok/s ({base_n} tokens in {base_t:.2f}s) | "
                f"Fine-tuned: {ft_tps:.1f} tok/s ({ft_n} tokens in {ft_t:.2f}s)"
            )

            results["generation"].append(
                {
                    "prompt": prompt,
                    "base_response": base_resp.strip(),
                    "finetuned_response": ft_resp.strip(),
                    "base_tokens_per_sec": round(base_tps, 1),
                    "finetuned_tokens_per_sec": round(ft_tps, 1),
                }
            )

        avg_base = sum(base_speeds) / len(base_speeds) if base_speeds else 0
        avg_ft = sum(ft_speeds) / len(ft_speeds) if ft_speeds else 0
        results["avg_tokens_per_sec"] = {
            "base": round(avg_base, 1),
            "fine_tuned": round(avg_ft, 1),
        }

        print_header("SPEED SUMMARY")
        print(f"  Avg tokens/sec — Base: {avg_base:.1f} | Fine-tuned: {avg_ft:.1f}")

    # ── Summary ─────────────────────────────────────────────────────────

    print_header("BENCHMARK COMPLETE")
    if results["perplexity"]:
        ppl = results["perplexity"]
        direction = "lower ↓ (better)" if ppl["improvement"] > 0 else "higher ↑ (worse)"
        print(
            f"  Perplexity: {ppl['base']:.2f} → {ppl['fine_tuned']:.2f} "
            f"({ppl['improvement_pct']:+.1f}% — {direction})"
        )
    if results.get("avg_tokens_per_sec"):
        spd = results["avg_tokens_per_sec"]
        print(f"  Speed:      {spd['base']:.1f} → {spd['fine_tuned']:.1f} tok/s")

    if args.output_json:
        Path(args.output_json).write_text(json.dumps(results, indent=2))
        log.info("Results saved to %s", args.output_json)


if __name__ == "__main__":
    main()
