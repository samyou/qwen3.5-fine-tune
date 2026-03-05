# Qwen3.5 Fine-tuning (CUDA / MPS / CPU)

Fine-tune Qwen3.5 using the HuggingFace stack (transformers + PEFT + TRL) with LoRA. Works on NVIDIA GPUs (CUDA), Apple Silicon (MPS), and CPU.

## Quick start

```bash
# Install dependencies
uv sync

# Fine-tune Qwen3.5-0.8B (fits in ~4 GB, runs on 8 GB Macs)
uv run finetune

# Quick test run (50 samples, 20 steps)
uv run finetune --max-samples 50 --max-steps 20

# Run inference after training
uv run finetune --max-steps 50 --test-inference
```

## Memory guide

| Model | CUDA bf16 VRAM | Float32 RAM (MPS/CPU) | Recommended Mac RAM |
|-------|---------------|----------------------|-------------------- |
| Qwen3.5-0.8B | ~2 GB | ~4 GB | 8 GB+ |
| Qwen3.5-2B | ~5 GB | ~9 GB | 16 GB+ |
| Qwen3.5-4B | ~9 GB | ~18 GB | 32 GB+ |

Tips for tight memory:
- Use `--max-seq-length 256` (default 512)
- Use `--batch-size 1` (already default)
- Use `--lora-r 8` instead of 16
- Use `--device cpu` as a last resort

## CLI options

```
Model:
  --model MODEL               HuggingFace model name (default: Qwen/Qwen3.5-0.8B)
  --max-seq-length N          Max sequence length (default: 512)

LoRA:
  --lora-r N                  LoRA rank (default: 16)
  --lora-alpha N              LoRA alpha (default: 16)

Data:
  --dataset DATASET           HF dataset, URL, or local file (default: laion/OIG chip2 JSONL)
  --dataset-split SPLIT       Dataset split (default: train)
  --max-samples N             Limit training samples (default: 1000)

Training:
  --batch-size N              Per-device batch size (default: 1)
  --grad-accum N              Gradient accumulation steps (default: 4)
  --lr RATE                   Learning rate (default: 2e-4)
  --max-steps N               Max training steps, -1 for epochs (default: 100)
  --num-epochs N              Number of epochs (default: 1)
  --warmup-steps N            Warmup steps (default: 10)
  --logging-steps N           Log every N steps (default: 1)
  --save-steps N              Save checkpoint every N steps (default: 50)
  --output-dir DIR            Output directory (default: outputs)
  --seed N                    Random seed (default: 3407)

Device:
  --device {cuda,mps,cpu}     Force a specific device (default: auto-detect)
  --force-cpu                 (deprecated) Force CPU even if GPU is available

Post-training:
  --test-inference            Run inference test after training
  --merge-and-save            Merge LoRA into base model and save full weights
```

## Dataset

The default dataset is the [laion/OIG unified_chip2](https://huggingface.co/datasets/laion/OIG). It has a pre-formatted `text` column.

The script also handles several other common formats automatically:

- **Alpaca-style**: columns `instruction`, `input`, `output`
- **Chat messages**: column `messages` (list of `{role, content}` dicts)
- **Q&A**: columns `question`, `answer`
- **Pre-formatted**: column `text`
- **Local files**: pass a `.json` or `.jsonl` path to `--dataset`
- **URLs**: pass a direct URL to a JSONL file

## Inference

After training, run prompts against your fine-tuned model:

```bash
# Single prompt
uv run infer "What is machine learning?"

# Interactive chat mode
uv run infer -i

# Greedy decoding, longer output
uv run infer "Explain LoRA" --no-sample --max-new-tokens 1024

# Use a specific checkpoint
uv run infer "Hello" --adapter-path outputs/checkpoint-50
```

```
Options:
  prompt                      Prompt to send (positional, optional with -i)
  --adapter-path PATH         Path to LoRA adapter directory (default: outputs/final_lora)
  --base-model MODEL          Base model name (default: Qwen/Qwen3.5-0.8B)
  --max-new-tokens N          Max tokens to generate (default: 512)
  --temperature FLOAT         Sampling temperature (default: 0.7)
  --top-p FLOAT               Top-p sampling (default: 0.9)
  --no-sample                 Use greedy decoding
  --interactive, -i           Interactive chat mode
  --force-cpu                 Force CPU
```

LoRA adapters are saved to `outputs/final_lora/`. You can also load them programmatically:

```python
from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base = AutoModelForCausalLM.from_pretrained("Qwen/Qwen3.5-0.8B")
model = PeftModel.from_pretrained(base, "outputs/final_lora")
model = model.merge_and_unload()  # optional: bake LoRA into weights

tokenizer = AutoTokenizer.from_pretrained("outputs/final_lora")
```

Or use `--merge-and-save` during training to get a standalone merged model in `outputs/final_merged/`.

## Benchmarking

Compare the base model against your fine-tuned model:

```bash
# Full benchmark (perplexity + generation comparison)
uv run benchmark

# Skip perplexity (generation only — much faster)
uv run benchmark --skip-perplexity

# Custom prompts
uv run benchmark --prompts "What is LoRA?" "Explain gradient descent."

# Save results to JSON
uv run benchmark --output-json results.json

# Use a different adapter checkpoint
uv run benchmark --adapter-path outputs/checkpoint-50
```

The benchmark measures:
- **Perplexity** on held-out samples from the training dataset (lower = better)
- **Generation quality** — side-by-side responses to test prompts
- **Inference speed** — tokens per second for each model