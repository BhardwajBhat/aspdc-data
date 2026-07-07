#!/usr/bin/env python3
"""Run the Hugging Face Mamba2 130M model.

Examples:
  uv run python main.py --prompt "The capital of France is"
  uv run python main.py --chat
"""

from __future__ import annotations

import argparse

import torch
import transformers.generation as hf_generation
from transformers import AutoTokenizer
from transformers.generation.utils import GenerateDecoderOnlyOutput

# mamba-ssm's generation module imports names that were removed/renamed in
# newer Transformers. ~/check used the same compatibility shim.
if not hasattr(hf_generation, "GreedySearchDecoderOnlyOutput"):
    hf_generation.GreedySearchDecoderOnlyOutput = GenerateDecoderOnlyOutput
if not hasattr(hf_generation, "SampleDecoderOnlyOutput"):
    hf_generation.SampleDecoderOnlyOutput = GenerateDecoderOnlyOutput

import mamba_ssm.modules.mamba2 as mamba2_module
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

DEFAULT_MODEL = "state-spaces/mamba2-130m"
DEFAULT_TOKENIZER = "EleutherAI/gpt-neox-20b"


def torch_dtype(name: str) -> torch.dtype:
    return {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32,
    }[name]


def load_model(model_name: str, device: str, dtype: torch.dtype, use_mem_eff_path: bool):
    model = MambaLMHeadModel.from_pretrained(
        model_name,
        device=device,
        dtype=dtype,
    ).eval()

    if not use_mem_eff_path:
        # Matches ~/check: avoid fused extension / cuDNN Conv1d ABI issues.
        torch.backends.cudnn.enabled = False
        mamba2_module.causal_conv1d_fn = None
        for module in model.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False

    return model


@torch.no_grad()
def generate(model, tokenizer, prompt: str, args: argparse.Namespace) -> str:
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(args.device)
    output_ids = model.generate(
        input_ids,
        max_length=input_ids.shape[1] + args.max_new_tokens,
        temperature=args.temperature,
        top_p=args.top_p,
        top_k=args.top_k,
    )
    return tokenizer.decode(output_ids[0], skip_special_tokens=True)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run state-spaces/mamba2-130m from Hugging Face")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    parser.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    parser.add_argument("--dtype", default="float16", choices=("float16", "bfloat16", "float32"))
    parser.add_argument("--prompt", default="Mamba is a state space model because")
    parser.add_argument("--max-new-tokens", type=int, default=64)
    parser.add_argument("--temperature", type=float, default=0.8)
    parser.add_argument("--top-p", type=float, default=0.9)
    parser.add_argument("--top-k", type=int, default=50)
    parser.add_argument("--use-mem-eff-path", action="store_true")
    parser.add_argument("--chat", action="store_true", help="start a tiny interactive prompt loop")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model = load_model(args.model, args.device, torch_dtype(args.dtype), args.use_mem_eff_path)

    print(f"Loaded {args.model} on {args.device} ({args.dtype})")
    if args.chat:
        print("Enter /quit to exit")
        while True:
            try:
                text = input("you> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if text in {"/quit", "/exit"}:
                break
            if text:
                print(generate(model, tokenizer, text, args))
        return

    print(generate(model, tokenizer, args.prompt, args))


if __name__ == "__main__":
    main()
