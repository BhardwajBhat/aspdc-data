#!/usr/bin/env python3
"""Evaluate SVD-LLM on the finalized plain-SVD schedule only.

Unlike watch_then_eval_asvd_svdllm.py, this builds SVD-LLM factors only for the
projections present in final_schedule.  It also defaults to no on-disk cache to
avoid writing a huge all-target cache.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import torch

import mamba_svdllm_search as svdllm


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def make_args(args: argparse.Namespace) -> SimpleNamespace:
    return SimpleNamespace(
        model=args.model,
        tokenizer=args.tokenizer,
        device=args.device,
        dtype=args.dtype,
        eval_limit=args.eval_limit,
        eval_batch_size=args.eval_batch_size,
        max_length=args.max_length,
        ratio_step=0.10,
        min_ratio=0.10,
        target_reduction=1.0,
        max_ppl_delta=None,
        max_steps=1,
        top_k_candidates=0,
        revisit_margin=-1,
        full_sweep_every=0,
        output=args.output,
        svd_cache=args.svdllm_cache,
        resume=False,
        use_mem_eff_path=args.use_mem_eff_path,
        calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len,
        calib_batch_size=args.calib_batch_size,
        damp=args.damp,
    )


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--plain-json", default="mamba2_2_7b_inx_out_svd_search.json")
    p.add_argument("--output", default="mamba2_2_7b_fixed_schedule_asvd_svdllm_eval.json")
    p.add_argument("--model", default="state-spaces/mamba2-2.7b")
    p.add_argument("--tokenizer", default="EleutherAI/gpt-neox-20b")
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    p.add_argument("--eval-limit", type=float, default=10)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--calib-seq-len", type=int, default=1024)
    p.add_argument("--calib-batch-size", type=int, default=1)
    p.add_argument("--damp", type=float, default=0.01)
    p.add_argument("--svdllm-cache", default="", help="Optional cache path. Empty disables disk cache.")
    p.add_argument("--use-mem-eff-path", action="store_true")
    args = p.parse_args()
    margs = make_args(args)

    plain_state = json.loads(Path(args.plain_json).read_text(encoding="utf-8"))
    schedule = {str(k): float(v) for k, v in (plain_state.get("final_schedule") or {}).items()}
    if not schedule:
        raise RuntimeError(f"No final_schedule found in {args.plain_json}")
    print(f"Loaded fixed schedule with {len(schedule)} projections", flush=True)

    out_path = Path(args.output)
    if out_path.exists():
        summary = json.loads(out_path.read_text(encoding="utf-8"))
    else:
        summary = {
            "plain_json": args.plain_json,
            "plain_final_ppl": plain_state.get("final_ppl"),
            "plain_final_delta": plain_state.get("final_relative_delta"),
            "plain_final_reductions": plain_state.get("final_reductions"),
            "fixed_schedule": schedule,
            "methods": {},
        }
    summary.setdefault("methods", {})

    probe_model, probe_tok = svdllm.load_base_model(margs)
    all_targets = svdllm.build_targets(probe_model)
    selected_names = set(schedule)
    selected_targets = [t for t in all_targets if t.name in selected_names]
    missing = sorted(selected_names - {t.name for t in selected_targets})
    if missing:
        raise RuntimeError(f"Schedule targets not found: {missing}")
    print(f"Building SVD-LLM factors for selected targets only: {len(selected_targets)} / {len(all_targets)}", flush=True)

    model_param_count = svdllm.total_params(probe_model)
    base_target_params = {t.name: svdllm.target_shapes(probe_model, t)[3] for t in all_targets}
    cache_path = Path(margs.svd_cache) if margs.svd_cache else None
    factor_cache = svdllm.build_svd_cache(probe_model, selected_targets, cache_path, args=margs, tokenizer=probe_tok)
    del probe_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tokenizer, manifest = svdllm.load_model_with_schedule(margs, schedule, factor_cache)
    ppl, results = svdllm.evaluate(model, tokenizer, margs)
    reductions = svdllm.schedule_reduction(base_target_params, manifest, model_param_count)
    result = {
        "method": "svdllm",
        "ppl": ppl,
        "results": results,
        "reductions": reductions,
        "manifest": manifest,
        "cache": margs.svd_cache,
        "cache_targets": len(selected_targets),
    }
    summary["methods"]["svdllm"] = result
    out_path.write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
    print(f"svdllm: ppl={ppl:.6g} reductions={reductions}", flush=True)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
