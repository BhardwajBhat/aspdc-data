#!/usr/bin/env python3
"""Grouped greedy plain-SVD search for Mamba2 in_proj.x/out_proj.

Like mamba_svd_search.py, but candidates are contiguous layer groups.  A group
candidate sets the same storage ratio/rank for the same projection kind across
N adjacent layers, e.g. with --layer-group-size 2:
  layers0-1.in_proj.x -> layer0.in_proj.x and layer1.in_proj.x both ratio=0.9
  layers0-1.out_proj  -> layer0.out_proj  and layer1.out_proj  both ratio=0.9

This reduces the candidate space by about the group size while enforcing tied
ranks within each group.
"""
from __future__ import annotations

import argparse, json, re
from pathlib import Path

import torch

import mamba_svd_search as base


def make_groups(targets, layer_group_size: int):
    groups = []
    by_kind = {}
    for t in targets:
        by_kind.setdefault(t.kind, []).append(t)
    for kind, ts in sorted(by_kind.items()):
        ts = sorted(ts, key=lambda t: t.layer)
        for i in range(0, len(ts), layer_group_size):
            chunk = ts[i : i + layer_group_size]
            if not chunk:
                continue
            layer0, layer1 = chunk[0].layer, chunk[-1].layer
            suffix = "in_proj.x" if kind == "in_proj_x" else "out_proj"
            groups.append({
                "name": f"layers{layer0}-{layer1}.{suffix}",
                "kind": kind,
                "layers": [t.layer for t in chunk],
                "targets": chunk,
                "target_names": [t.name for t in chunk],
            })
    groups.sort(key=lambda g: (g["layers"][0], g["kind"]))
    return groups


def group_current_ratio(schedule: dict[str, float], group: dict):
    vals = [schedule.get(name) for name in group["target_names"]]
    present = [v for v in vals if v is not None]
    if not present:
        return None
    # Group runs should keep these equal.  If resuming from a manually edited or
    # ungrouped schedule, use the minimum/current-most-compressed value to avoid
    # accidentally increasing compression ratio for any member.
    return min(float(v) for v in present)


def candidate_id(candidate: dict):
    return candidate["group"], float(candidate["ratio"])


def latest_records(history):
    out = {}
    for r in history:
        c = r.get("candidate")
        if c and "group" in c:
            out[candidate_id(c)] = r
    return out


def select_group_candidates(groups, schedule, history, step, args, current_ppl):
    latest = latest_records(history)
    tried_this_step = {
        candidate_id(r["candidate"])
        for r in history
        if r.get("step") == step and r.get("candidate") and "group" in r["candidate"]
    }
    full_sweep = bool(args.full_sweep_every and step % args.full_sweep_every == 0)
    if getattr(args, "initial_full_sweep", False) and step == 1:
        full_sweep = True
    threshold = current_ppl * (1.0 + args.revisit_margin)
    candidates = []
    skipped_bad = skipped_tried = 0
    for g in groups:
        current = group_current_ratio(schedule, g)
        ratio = base.next_ratio(current, args.ratio_step, args.min_ratio)
        if ratio is None:
            continue
        cid = (g["name"], float(ratio))
        if cid in tried_this_step:
            skipped_tried += 1
            continue
        prev = latest.get(cid)
        if prev is not None and not full_sweep and args.revisit_margin >= 0 and float(prev["ppl"]) > threshold:
            skipped_bad += 1
            continue
        candidates.append((g, ratio, prev))
    candidates.sort(key=lambda x: (x[2] is not None, float("inf") if x[2] is None else float(x[2]["ppl"]), x[0]["layers"][0], x[0]["kind"]))
    if args.top_k_candidates > 0 and not full_sweep:
        candidates = candidates[: args.top_k_candidates]
    print(
        f"Group candidate selection: run={len(candidates)} skipped_bad={skipped_bad} "
        f"skipped_already_tried_step={skipped_tried} threshold_ppl={threshold:.6g} "
        f"top_k={args.top_k_candidates} full_sweep={full_sweep}",
        flush=True,
    )
    return candidates


def parse_args():
    p = argparse.ArgumentParser(description="Grouped greedy SVD search over Mamba2 in_proj.x and out_proj")
    p.add_argument("--model", default=base.DEFAULT_MODEL)
    p.add_argument("--tokenizer", default=base.DEFAULT_TOKENIZER)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    p.add_argument("--eval-limit", type=float, default=10)
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--ratio-step", type=float, default=0.10)
    p.add_argument("--min-ratio", type=float, default=0.10)
    p.add_argument("--target-reduction", type=float, default=0.10)
    p.add_argument("--max-ppl-delta", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument("--top-k-candidates", type=int, default=8)
    p.add_argument("--revisit-margin", type=float, default=0.02)
    p.add_argument("--full-sweep-every", type=int, default=0)
    p.add_argument("--initial-full-sweep", action="store_true", help="Evaluate all groups on step 1 before using top-k filtering on later steps.")
    p.add_argument("--layer-group-size", type=int, default=2, help="Tie same-kind projections across this many adjacent layers.")
    p.add_argument("--output", default="mamba2_2_7b_inx_out_svd_group2_search.json")
    p.add_argument("--svd-cache", default="mamba2_2_7b_inx_out_svd_cache.pt")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--use-mem-eff-path", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    if args.layer_group_size < 1:
        raise ValueError("--layer-group-size must be >= 1")
    output = Path(args.output)

    probe_model, probe_tok = base.load_base_model(args)
    targets = base.build_targets(probe_model)
    groups = make_groups(targets, args.layer_group_size)
    model_param_count = base.total_params(probe_model)
    base_target_params = {t.name: base.target_shapes(probe_model, t)[3] for t in targets}
    print(f"Found {len(targets)} targets in {len(groups)} groups; group_size={args.layer_group_size}; model params={model_param_count:,}", flush=True)
    print(f"Target params={sum(base_target_params.values()):,}", flush=True)
    factor_cache = base.build_svd_cache(probe_model, targets, Path(args.svd_cache) if args.svd_cache else None)

    if args.resume and output.exists():
        state = json.loads(output.read_text(encoding="utf-8"))
        baseline_ppl = state["baseline_ppl"]
        history = state["history"]
        schedule = dict(state.get("final_schedule", {}))
    else:
        baseline_ppl, baseline_results = base.evaluate(probe_model, probe_tok, args)
        history = [{"step": 0, "accepted": True, "candidate": None, "ppl": baseline_ppl, "relative_delta": 0.0}]
        schedule = {}
        state = {
            "model": args.model,
            "compression": "plain_svd_grouped_greedy_in_proj_x_out_proj",
            "layer_group_size": args.layer_group_size,
            "groups": [{k: v for k, v in g.items() if k != "targets"} for g in groups],
            "baseline_ppl": baseline_ppl,
            "baseline_results": baseline_results,
            "model_param_count": model_param_count,
            "base_target_params": base_target_params,
            "history": history,
            "final_schedule": schedule,
            "max_ppl_delta": args.max_ppl_delta,
            "top_k_candidates": args.top_k_candidates,
            "revisit_margin": args.revisit_margin,
            "initial_full_sweep": args.initial_full_sweep,
        }
        output.write_text(json.dumps(state, indent=2, default=base.json_default), encoding="utf-8")

    del probe_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    start_step = 1 + max((r["step"] for r in history if r.get("accepted")), default=0)
    for step in range(start_step, args.max_steps + 1):
        print(f"\n=== grouped greedy step {step}; current schedule entries={len(schedule)} ===", flush=True)
        current_ppl = base.accepted_ppl_from_history(history, baseline_ppl)
        existing = [r for r in history if r.get("step") == step and r.get("candidate")]
        best_record = min(existing, key=lambda r: r["ppl"], default=None)
        candidates = select_group_candidates(groups, schedule, history, step, args, current_ppl)

        for g, ratio, prev in candidates:
            trial_schedule = dict(schedule)
            for name in g["target_names"]:
                trial_schedule[name] = ratio
            candidate = {"group": g["name"], "kind": g["kind"], "layers": g["layers"], "names": g["target_names"], "ratio": ratio}
            print(f"Trying {candidate}" + (" (new)" if prev is None else f" (previous ppl={prev['ppl']:.6g})"), flush=True)
            model, tokenizer, manifest = base.load_model_with_schedule(args, trial_schedule, factor_cache)
            ppl, results = base.evaluate(model, tokenizer, args)
            reductions = base.schedule_reduction(base_target_params, manifest, model_param_count)
            del model
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            record = {
                "step": step,
                "accepted": False,
                "candidate": candidate,
                "ppl": ppl,
                "relative_delta": ppl / baseline_ppl - 1.0,
                "schedule": trial_schedule,
                "reductions": reductions,
                "manifest": manifest,
                "results": results,
            }
            history.append(record)
            if best_record is None or ppl < best_record["ppl"]:
                best_record = record
            state.update({"history": history, "final_schedule": schedule})
            output.write_text(json.dumps(state, indent=2, default=base.json_default), encoding="utf-8")

        if best_record is None:
            print("No more candidates passed the top-k/revisit filter.", flush=True)
            break
        if args.max_ppl_delta is not None and best_record["relative_delta"] > args.max_ppl_delta:
            print(f"Best candidate {best_record['candidate']} delta={best_record['relative_delta']:.4%} exceeds max; stopping.", flush=True)
            state["stopped_reason"] = "max_ppl_delta"
            state["rejected_best_candidate"] = best_record
            output.write_text(json.dumps(state, indent=2, default=base.json_default), encoding="utf-8")
            break

        best_record["accepted"] = True
        schedule = dict(best_record["schedule"])
        state.update({
            "final_schedule": schedule,
            "final_ppl": best_record["ppl"],
            "final_relative_delta": best_record["relative_delta"],
            "final_reductions": best_record["reductions"],
            "final_manifest": best_record["manifest"],
        })
        output.write_text(json.dumps(state, indent=2, default=base.json_default), encoding="utf-8")
        print(f"ACCEPTED {best_record['candidate']} ppl={best_record['ppl']:.6g} delta={best_record['relative_delta']:.4%} whole_reduction={best_record['reductions']['whole_model_reduction']:.4%}", flush=True)
        if best_record["reductions"]["whole_model_reduction"] >= args.target_reduction:
            print(f"Reached target whole-model reduction {args.target_reduction:.2%}", flush=True)
            break

    print(f"Wrote grouped search state to {output}", flush=True)


if __name__ == "__main__":
    main()
