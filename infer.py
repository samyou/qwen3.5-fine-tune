#!/usr/bin/env python3
"""Run inference on a fine-tuned Qwen3.5 LoRA model."""

import argparse
import sys
from threading import Thread

import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer, TextIteratorStreamer


def detect_device() -> str:
    if torch.backends.mps.is_available() and torch.backends.mps.is_built():
        return "mps"
    return "cpu"


def load_model(base_model: str, adapter_path: str, device: str):
    tokenizer = AutoTokenizer.from_pretrained(adapter_path, trust_remote_code=True)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
        tokenizer.pad_token_id = tokenizer.eos_token_id

    base = AutoModelForCausalLM.from_pretrained(
        base_model,
        dtype=torch.float32,
        trust_remote_code=True,
        attn_implementation="eager",
    )
    model = PeftModel.from_pretrained(base, adapter_path)
    model = model.merge_and_unload()
    model.to(device)
    model.eval()
    return model, tokenizer


def generate(model, tokenizer, prompt: str, device: str, stream: bool = False, **kwargs):
    messages = [{"role": "user", "content": prompt}]
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    inputs = tokenizer(text, return_tensors="pt").to(device)

    gen_kwargs = dict(
        **inputs,
        max_new_tokens=kwargs.get("max_new_tokens", 512),
        do_sample=kwargs.get("do_sample", True),
        temperature=kwargs.get("temperature", 0.7),
        top_p=kwargs.get("top_p", 0.9),
        pad_token_id=tokenizer.pad_token_id,
    )

    if stream:
        streamer = TextIteratorStreamer(tokenizer, skip_prompt=True, skip_special_tokens=True)
        gen_kwargs["streamer"] = streamer
        thread = Thread(target=model.generate, kwargs=gen_kwargs)
        thread.start()
        for chunk in streamer:
            yield chunk
        thread.join()
    else:
        with torch.no_grad():
            output_ids = model.generate(**gen_kwargs)
        yield tokenizer.decode(
            output_ids[0][inputs["input_ids"].shape[1]:],
            skip_special_tokens=True,
        )


def parse_args():
    p = argparse.ArgumentParser(
        description="Run inference on a fine-tuned Qwen3.5 LoRA model",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    p.add_argument("prompt", nargs="?", help="Prompt to send to the model")
    p.add_argument("--adapter-path", default="outputs/final_lora",
                    help="Path to LoRA adapter directory")
    p.add_argument("--base-model", default="Qwen/Qwen3.5-0.8B",
                    help="Base model name")
    p.add_argument("--max-new-tokens", type=int, default=512)
    p.add_argument("--temperature", type=float, default=0.7)
    p.add_argument("--top-p", type=float, default=0.9)
    p.add_argument("--no-sample", action="store_true",
                    help="Use greedy decoding instead of sampling")
    p.add_argument("--no-stream", action="store_true",
                    help="Disable streaming and wait for full response")
    p.add_argument("--interactive", "-i", action="store_true",
                    help="Enter interactive chat mode")
    p.add_argument("--force-cpu", action="store_true")
    return p.parse_args()


def interactive_loop(model, tokenizer, device, stream, gen_kwargs):
    print("Interactive mode — type 'quit' or 'exit' to stop.\n")
    while True:
        try:
            prompt = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not prompt or prompt.lower() in ("quit", "exit"):
            break
        sys.stdout.write("\nAssistant: ")
        for chunk in generate(model, tokenizer, prompt, device, stream=stream, **gen_kwargs):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n\n")


def main():
    args = parse_args()

    if not args.prompt and not args.interactive:
        print("Provide a prompt or use --interactive / -i for chat mode.", file=sys.stderr)
        sys.exit(1)

    device = "cpu" if args.force_cpu else detect_device()
    print(f"Loading model on {device}...")

    model, tokenizer = load_model(args.base_model, args.adapter_path, device)
    print("Model loaded.\n")

    gen_kwargs = dict(
        max_new_tokens=args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        do_sample=not args.no_sample,
    )

    if args.interactive:
        interactive_loop(model, tokenizer, device, not args.no_stream, gen_kwargs)
    else:
        sys.stdout.write("Assistant: ")
        for chunk in generate(model, tokenizer, args.prompt, device, stream=not args.no_stream, **gen_kwargs):
            sys.stdout.write(chunk)
            sys.stdout.flush()
        sys.stdout.write("\n")


if __name__ == "__main__":
    main()
