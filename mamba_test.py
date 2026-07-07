#!/usr/bin/env python3
"""Run lm-eval benchmarks on Hugging Face Mamba2 130M.

Default tasks:
  - wikitext
  - arc_challenge (ARC-C)
  - arc_easy (ARC-E)
  - openbookqa
  - lambada_openai

Example:
  uv run python mamba_test.py
  uv run python mamba_test.py --limit 10 --batch-size 1
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import transformers.generation as hf_generation
from transformers import AutoTokenizer
from transformers.generation.utils import GenerateDecoderOnlyOutput

# Compatibility shim used in ~/check for mamba-ssm + newer transformers.
if not hasattr(hf_generation, "GreedySearchDecoderOnlyOutput"):
    hf_generation.GreedySearchDecoderOnlyOutput = GenerateDecoderOnlyOutput
if not hasattr(hf_generation, "SampleDecoderOnlyOutput"):
    hf_generation.SampleDecoderOnlyOutput = GenerateDecoderOnlyOutput

import mamba_ssm.modules.mamba2 as mamba2_module
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

DEFAULT_MODEL = "state-spaces/mamba2-130m"
DEFAULT_TOKENIZER = "EleutherAI/gpt-neox-20b"
DEFAULT_TASKS = (
    "wikitext",
    "arc_challenge",
    "arc_easy",
    "openbookqa",
    "lambada_openai",
)


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def normalize_limit(limit: float | None) -> int | float | None:
    if limit is None:
        return None
    if limit >= 1 and limit.is_integer():
        return int(limit)
    return limit


def json_default(value):
    if callable(value):
        return f"<function {getattr(value, '__name__', type(value).__name__)}>"
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def load_lm(args: argparse.Namespace) -> HFLM:
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model = MambaLMHeadModel.from_pretrained(
        args.model,
        device=args.device,
        dtype=torch_dtype(args.dtype),
    ).eval()

    if not args.use_mem_eff_path:
        # Matches ~/check: avoid fused extension / cuDNN Conv1d ABI issues.
        torch.backends.cudnn.enabled = False
        mamba2_module.causal_conv1d_fn = None
        disabled_layers = 0
        for module in model.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False
                disabled_layers += 1
        print(f"Disabled fused Mamba2 memory-efficient path on {disabled_layers} layers.")

    # lm-eval expects preloaded torch modules to expose .device.
    model.device = torch.device(args.device)

    return HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=args.batch_size,
        max_length=args.max_length,
        device=args.device,
        dtype=torch_dtype(args.dtype),
    )


def reset_peak_memory(device: str) -> None:
    if torch.device(device).type == "cuda" and torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats(device)


def memory_summary(device: str) -> dict:
    if torch.device(device).type != "cuda" or not torch.cuda.is_available():
        return {"device": device, "cuda_available": False}
    return {
        "device": device,
        "cuda_available": True,
        "max_memory_allocated_bytes": torch.cuda.max_memory_allocated(device),
        "max_memory_reserved_bytes": torch.cuda.max_memory_reserved(device),
        "max_memory_allocated_gib": torch.cuda.max_memory_allocated(device) / 1024**3,
        "max_memory_reserved_gib": torch.cuda.max_memory_reserved(device) / 1024**3,
    }


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="lm-eval for state-spaces/mamba2-130m")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--tasks", default=",".join(DEFAULT_TASKS))
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=2048)
    parser.add_argument("--limit", type=float, default=None, help="Smoke-test limit: integer count or fraction.")
    parser.add_argument("--output", default="mamba2_130m_lm_eval_results.json")
    parser.add_argument("--bootstrap-iters", type=int, default=0)
    parser.add_argument("--use-mem-eff-path", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tasks = [task.strip() for task in args.tasks.split(",") if task.strip()]

    lm = load_lm(args)
    reset_peak_memory(args.device)
    results = simple_evaluate(
        model=lm,
        tasks=tasks,
        batch_size=args.batch_size,
        limit=normalize_limit(args.limit),
        bootstrap_iters=args.bootstrap_iters,
        log_samples=False,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no results")

    memory = memory_summary(args.device)
    results.setdefault("config", {})["memory"] = memory

    output_path = Path(args.output)
    output_path.write_text(json.dumps(results, indent=2, default=json_default), encoding="utf-8")

    print(make_table(results))
    if memory.get("cuda_available"):
        print(
            "\nPeak CUDA memory: "
            f"allocated={memory['max_memory_allocated_gib']:.3f} GiB, "
            f"reserved={memory['max_memory_reserved_gib']:.3f} GiB"
        )
    print(f"\nWrote full results to {output_path}")


if __name__ == "__main__":
    main()
