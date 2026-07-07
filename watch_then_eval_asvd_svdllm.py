#!/usr/bin/env python3
"""Wait for the current plain-SVD search, then eval ASVD and SVD-LLM on its final schedule.

This reads the finalized `final_schedule` from the plain SVD search JSON, then
applies exactly those target ratios/ranks to:
  1. ASVD factors
  2. SVD-LLM whitened factors, without fine-tuning

It writes one summary JSON with both WikiText metrics.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

import torch


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def zmx_completed(session: str) -> bool:
    try:
        history = subprocess.check_output(
            ["zmx", "history", session], text=True, stderr=subprocess.STDOUT
        )
    except Exception:
        return False
    return "ZMX_TASK_COMPLETED:" in history


def matching_process_running(pattern: str) -> bool:
    try:
        out = subprocess.check_output(["pgrep", "-af", pattern], text=True)
    except subprocess.CalledProcessError:
        return False
    return any("watch_then_eval_asvd_svdllm.py" not in line for line in out.splitlines())


def wait_for_plain(args: argparse.Namespace) -> None:
    print(f"Watching plain run json={args.plain_json}", flush=True)
    while True:
        done_by_zmx = zmx_completed(args.zmx_session) if args.zmx_session else False
        running = matching_process_running(args.process_pattern) if args.process_pattern else False
        exists = Path(args.plain_json).exists()
        print(
            f"wait: zmx_done={done_by_zmx} process_running={running} json_exists={exists}",
            flush=True,
        )
        if done_by_zmx or (exists and not running):
            return
        time.sleep(args.poll_seconds)


def load_final_schedule(path: Path) -> tuple[dict[str, float], dict]:
    state = json.loads(path.read_text(encoding="utf-8"))
    schedule = state.get("final_schedule") or {}
    if not schedule:
        raise RuntimeError(f"No final_schedule found in {path}")
    print(f"Loaded final schedule with {len(schedule)} entries from {path}", flush=True)
    print(json.dumps(schedule, indent=2), flush=True)
    return {str(k): float(v) for k, v in schedule.items()}, state


def make_module_args(args: argparse.Namespace, *, svd_cache: str, output: str) -> SimpleNamespace:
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
        output=output,
        svd_cache=svd_cache,
        resume=False,
        use_mem_eff_path=args.use_mem_eff_path,
        calib_samples=args.calib_samples,
        calib_seq_len=args.calib_seq_len,
        calib_batch_size=args.calib_batch_size,
        damp=args.damp,
        alpha=args.alpha,
        scale_eps=args.scale_eps,
    )


def eval_method(method_name: str, module, schedule: dict[str, float], margs: SimpleNamespace) -> dict:
    print(f"\n===== Evaluating {method_name} on fixed plain-SVD schedule =====", flush=True)
    print(f"cache={margs.svd_cache}", flush=True)

    probe_model, probe_tok = module.load_base_model(margs)
    targets = module.build_targets(probe_model)
    model_param_count = module.total_params(probe_model)
    base_target_params = {t.name: module.target_shapes(probe_model, t)[3] for t in targets}
    factor_cache = module.build_svd_cache(
        probe_model,
        targets,
        Path(margs.svd_cache) if margs.svd_cache else None,
        args=margs,
        tokenizer=probe_tok,
    )
    del probe_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    model, tokenizer, manifest = module.load_model_with_schedule(margs, schedule, factor_cache)
    ppl, results = module.evaluate(model, tokenizer, margs)
    reductions = module.schedule_reduction(base_target_params, manifest, model_param_count)
    del model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    return {
        "method": method_name,
        "ppl": ppl,
        "results": results,
        "reductions": reductions,
        "manifest": manifest,
        "cache": margs.svd_cache,
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--plain-json", default="mamba2_2_7b_inx_out_svd_search.json")
    p.add_argument("--zmx-session", default="mamba27")
    p.add_argument("--process-pattern", default="mamba_svd_search.py --model state-spaces/mamba2-2.7b")
    p.add_argument("--poll-seconds", type=int, default=60)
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
    p.add_argument("--alpha", type=float, default=0.5)
    p.add_argument("--scale-eps", type=float, default=1e-6)
    p.add_argument("--asvd-cache", default="mamba2_2_7b_inx_out_asvd_fixed_cache.pt")
    p.add_argument("--svdllm-cache", default="mamba2_2_7b_inx_out_svdllm_fixed_cache.pt")
    p.add_argument("--output", default="mamba2_2_7b_fixed_schedule_asvd_svdllm_eval.json")
    p.add_argument("--use-mem-eff-path", action="store_true")
    p.add_argument("--no-wait", action="store_true", help="Do not wait; immediately use current final_schedule.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if not args.no_wait:
        wait_for_plain(args)

    schedule, plain_state = load_final_schedule(Path(args.plain_json))
    summary = {
        "plain_json": args.plain_json,
        "plain_final_ppl": plain_state.get("final_ppl"),
        "plain_final_delta": plain_state.get("final_relative_delta"),
        "plain_final_reductions": plain_state.get("final_reductions"),
        "fixed_schedule": schedule,
        "methods": {},
    }
    Path(args.output).write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")

    import mamba_asvd_search
    import mamba_svdllm_search

    for method_name, module, cache in [
        ("asvd", mamba_asvd_search, args.asvd_cache),
        ("svdllm", mamba_svdllm_search, args.svdllm_cache),
    ]:
        margs = make_module_args(args, svd_cache=cache, output=args.output)
        result = eval_method(method_name, module, schedule, margs)
        summary["methods"][method_name] = result
        Path(args.output).write_text(json.dumps(summary, indent=2, default=json_default), encoding="utf-8")
        print(
            f"{method_name}: ppl={result['ppl']:.6g} reductions={result['reductions']}",
            flush=True,
        )

    print(f"Wrote {args.output}", flush=True)


if __name__ == "__main__":
    main()
