#!/usr/bin/env python3
"""Fine-tune Qwen3.5 using LoRA (supports CUDA, MPS, and CPU).

Uses the HuggingFace stack (transformers + PEFT + TRL).
"""

import argparse
import logging
import os
from pathlib import Path

import torch
from datasets import load_dataset
from peft import LoraConfig, TaskType, get_peft_model
from transformers import AutoModelForCausalLM, AutoTokenizer
from trl import SFTConfig, SFTTrainer

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger(__name__)


def detect_device() -> str:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name(0)
        log.info("Using CUDA backend (%s)", name)
        return "cuda"
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available() and torch.backends.mps.is_built():
        log.info("Using MPS (Apple Silicon) backend")
        return "mps"
    log.warning("No GPU available — falling back to CPU")
    return "cpu"


def _model_kwargs_for_device(device: str) -> dict:
    """Return dtype and attn_implementation appropriate for the target device."""
    if device == "cuda":
        bf16_ok = torch.cuda.is_bf16_supported()
        return {
            "torch_dtype": torch.bfloat16 if bf16_ok else torch.float16,
            "attn_implementation": "sdpa",
        }
    # MPS doesn't support flash/SDPA training kernels or half-precision reliably
    return {
        "torch_dtype": torch.float32,
        "attn_implementation": "eager",
    }


def load_model_and_tokenizer(
    model_name: str,
    max_seq_length: int,
    device: str,
):
    log.info("Loading tokenizer: %s", model_name)
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        model_max_length=max_seq_length,
        trust_remote_code=True,
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    kwargs = _model_kwargs_for_device(device)
    log.info("Loading model: %s (%s, %s)", model_name,
             kwargs["torch_dtype"], kwargs["attn_implementation"])
    model = AutoModelForCausalLM.from_pretrained(
        model_name,
        trust_remote_code=True,
        **kwargs,
    )
    return model, tokenizer


def apply_lora(model, r: int = 16, lora_alpha: int = 16):
    config = LoraConfig(
        r=r,
        lora_alpha=lora_alpha,
        target_modules=[
            "q_proj", "k_proj", "v_proj", "o_proj",
            "gate_proj", "up_proj", "down_proj",
        ],
        lora_dropout=0,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, config)
    model.print_trainable_parameters()
    return model


def format_to_chat(example: dict, tokenizer) -> dict:
    """Convert common dataset formats into a single 'text' field via chat template."""
    if "instruction" in example:
        content = example["instruction"]
        if example.get("input"):
            content += "\n\n" + example["input"]
        messages = [
            {"role": "user", "content": content},
            {"role": "assistant", "content": example.get("output", "")},
        ]
    elif "messages" in example:
        messages = example["messages"]
    elif "question" in example and "answer" in example:
        messages = [
            {"role": "user", "content": example["question"]},
            {"role": "assistant", "content": example["answer"]},
        ]
    elif "text" in example:
        return {"text": example["text"]}
    else:
        raise ValueError(f"Unsupported dataset format. Columns: {list(example.keys())}")

    text = tokenizer.apply_chat_template(
        messages, tokenize=False, add_generation_prompt=False
    )
    return {"text": text}


def prepare_dataset(dataset_path: str, split: str, max_samples: int | None, tokenizer):
    log.info("Loading dataset: %s", dataset_path)
    if dataset_path.startswith("http://") or dataset_path.startswith("https://"):
        ds = load_dataset("json", data_files={"train": dataset_path}, split="train")
    elif Path(dataset_path).exists():
        ext = Path(dataset_path).suffix.lstrip(".")
        fmt = {"jsonl": "json"}.get(ext, ext)
        ds = load_dataset(fmt, data_files={"train": dataset_path}, split="train")
    else:
        ds = load_dataset(dataset_path, split=split)

    if max_samples:
        ds = ds.select(range(min(max_samples, len(ds))))

    if "text" not in ds.column_names:
        ds = ds.map(
            lambda x: format_to_chat(x, tokenizer),
            remove_columns=ds.column_names,
        )

    log.info("Dataset ready — %d examples", len(ds))
    log.info("Sample (first 300 chars): %s", ds[0]["text"][:300])
    return ds


def test_inference(model, tokenizer, device: str, prompt: str = "Hello, who are you?"):
    """Quick sanity check after training."""
    log.info("Running inference test...")
    model.eval()
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=128,
            do_sample=True,
            temperature=0.7,
            top_p=0.9,
        )
    response = tokenizer.decode(outputs[0][inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    log.info("Prompt:   %s", prompt)
    log.info("Response: %s", response)


def parse_args():
    p = argparse.ArgumentParser(
        description="Fine-tune Qwen3.5 with LoRA (CUDA / MPS / CPU)",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    g = p.add_argument_group("Model")
    g.add_argument("--model", default="Qwen/Qwen3.5-0.8B",
                    help="HuggingFace model name (0.8B fits in ~4GB RAM)")
    g.add_argument("--max-seq-length", type=int, default=512,
                    help="Max sequence length (lower = less memory)")

    g = p.add_argument_group("LoRA")
    g.add_argument("--lora-r", type=int, default=16, help="LoRA rank")
    g.add_argument("--lora-alpha", type=int, default=16, help="LoRA alpha")

    OIG_DATASET = (
        "https://huggingface.co/datasets/laion/OIG/resolve/main/unified_chip2.jsonl"
    )
    g = p.add_argument_group("Data")
    g.add_argument("--dataset", default=OIG_DATASET,
                    help="HuggingFace dataset name, URL, or local file path")
    g.add_argument("--dataset-split", default="train")
    g.add_argument("--max-samples", type=int, default=1000,
                    help="Limit training samples (None = use all)")

    g = p.add_argument_group("Training")
    g.add_argument("--batch-size", type=int, default=1)
    g.add_argument("--grad-accum", type=int, default=4,
                    help="Gradient accumulation steps (effective batch = batch-size * grad-accum)")
    g.add_argument("--lr", type=float, default=2e-4, help="Learning rate")
    g.add_argument("--max-steps", type=int, default=100,
                    help="Max training steps (set -1 to train full epochs)")
    g.add_argument("--num-epochs", type=int, default=1)
    g.add_argument("--warmup-steps", type=int, default=10)
    g.add_argument("--logging-steps", type=int, default=1)
    g.add_argument("--save-steps", type=int, default=50)
    g.add_argument("--output-dir", default="outputs")
    g.add_argument("--seed", type=int, default=3407)

    g = p.add_argument_group("Device")
    g.add_argument("--device", type=str, default=None, choices=["cuda", "mps", "cpu"],
                    help="Force a specific device (default: auto-detect)")
    g.add_argument("--force-cpu", action="store_true",
                    help="(deprecated, use --device cpu) Force CPU even if GPU is available")

    g = p.add_argument_group("Post-training")
    g.add_argument("--test-inference", action="store_true",
                    help="Run a quick inference test after training")
    g.add_argument("--merge-and-save", action="store_true",
                    help="Merge LoRA into base model and save full weights")

    return p.parse_args()


def _training_config_for_device(device: str) -> dict:
    """Return SFTConfig overrides tailored to the target device."""
    if device == "cuda":
        bf16_ok = torch.cuda.is_bf16_supported()
        return {
            "optim": "adamw_torch_fused",
            "bf16": bf16_ok,
            "fp16": not bf16_ok,
            "dataloader_pin_memory": True,
        }
    # MPS & CPU: no fused optimiser, no half precision, no pinned memory
    return {
        "optim": "adamw_torch",
        "bf16": False,
        "fp16": False,
        "dataloader_pin_memory": False,
    }


def main():
    args = parse_args()

    if args.device:
        device = args.device
    elif args.force_cpu:
        device = "cpu"
    else:
        device = detect_device()

    if device == "mps":
        os.environ["PYTORCH_MPS_HIGH_WATERMARK_RATIO"] = "0.0"

    model, tokenizer = load_model_and_tokenizer(args.model, args.max_seq_length, device)
    model = apply_lora(model, r=args.lora_r, lora_alpha=args.lora_alpha)

    model.enable_input_require_grads()
    model.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )

    dataset = prepare_dataset(
        args.dataset, args.dataset_split, args.max_samples, tokenizer
    )

    device_overrides = _training_config_for_device(device)
    training_args = SFTConfig(
        output_dir=args.output_dir,
        max_length=args.max_seq_length,
        packing=False,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        max_steps=args.max_steps if args.max_steps > 0 else -1,
        num_train_epochs=args.num_epochs,
        warmup_steps=args.warmup_steps,
        logging_steps=args.logging_steps,
        save_steps=args.save_steps,
        save_total_limit=2,
        seed=args.seed,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        report_to="none",
        **device_overrides,
    )

    trainer = SFTTrainer(
        model=model,
        processing_class=tokenizer,
        train_dataset=dataset,
        args=training_args,
    )

    log.info("Starting training on %s  (effective batch size = %d)",
             device, args.batch_size * args.grad_accum)
    trainer.train()

    # Save LoRA adapters
    save_path = str(Path(args.output_dir) / "final_lora")
    log.info("Saving LoRA adapters → %s", save_path)
    trainer.save_model(save_path)
    tokenizer.save_pretrained(save_path)

    # Optionally merge LoRA into base model
    if args.merge_and_save:
        log.info("Merging LoRA adapters into base model...")
        merged = model.merge_and_unload()
        merged_path = str(Path(args.output_dir) / "final_merged")
        merged.save_pretrained(merged_path)
        tokenizer.save_pretrained(merged_path)
        log.info("Merged model saved → %s", merged_path)

    if args.test_inference:
        test_inference(model, tokenizer, device)

    log.info("Done! LoRA adapters: %s", save_path)


if __name__ == "__main__":
    main()
