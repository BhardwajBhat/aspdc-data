#!/usr/bin/env python3
"""Evaluate SVD-LLM with the same compression ratio on every Mamba2 in_proj.x/out_proj target.

The uniform ratio is chosen to match the final target reduction from the greedy
plain-SVD search.  No disk cache is written by default.
"""
from __future__ import annotations

import argparse, json, math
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


def make_args(a):
    return SimpleNamespace(
        model=a.model, tokenizer=a.tokenizer, device=a.device, dtype=a.dtype,
        eval_limit=a.eval_limit, eval_batch_size=a.eval_batch_size, max_length=a.max_length,
        ratio_step=0.10, min_ratio=0.10, target_reduction=1.0, max_ppl_delta=None,
        max_steps=1, top_k_candidates=0, revisit_margin=-1, full_sweep_every=0,
        output=a.output, svd_cache=a.svdllm_cache, resume=False,
        use_mem_eff_path=a.use_mem_eff_path,
        calib_samples=a.calib_samples, calib_seq_len=a.calib_seq_len,
        calib_batch_size=a.calib_batch_size, damp=a.damp,
    )


def rank_for_ratio(comp_out, in_features, ratio):
    dense = comp_out * in_features
    rank = math.floor((ratio * dense) / (comp_out + in_features))
    rank = max(1, min(rank, comp_out, in_features))
    if rank * (comp_out + in_features) >= dense:
        return None
    return rank


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plain-json', default='mamba2_2_7b_inx_out_svd_search.json')
    p.add_argument('--output', default='mamba2_2_7b_uniform_all_targets_svdllm_eval.json')
    p.add_argument('--model', default='state-spaces/mamba2-2.7b')
    p.add_argument('--tokenizer', default='EleutherAI/gpt-neox-20b')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', choices=('float16','bfloat16','float32'), default='float16')
    p.add_argument('--eval-limit', type=float, default=10)
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--calib-samples', type=int, default=64)
    p.add_argument('--calib-seq-len', type=int, default=1024)
    p.add_argument('--calib-batch-size', type=int, default=1)
    p.add_argument('--damp', type=float, default=0.01)
    p.add_argument('--svdllm-cache', default='', help='Optional cache path. Empty disables disk cache.')
    p.add_argument('--use-mem-eff-path', action='store_true')
    a=p.parse_args()
    margs=make_args(a)

    plain=json.loads(Path(a.plain_json).read_text())
    target_reduction=float(plain['final_reductions']['target_reduction'])
    uniform_ratio=1.0-target_reduction
    print(f"matching greedy target_reduction={target_reduction:.9f}; uniform storage ratio={uniform_ratio:.9f}", flush=True)

    probe_model, probe_tok = svdllm.load_base_model(margs)
    targets = svdllm.build_targets(probe_model)
    model_params=svdllm.total_params(probe_model)
    base_target_params={t.name: svdllm.target_shapes(probe_model,t)[3] for t in targets}
    schedule={t.name: uniform_ratio for t in targets}

    # Report exact rank/param result after flooring.
    total_saved=0
    ranks={}
    for t in targets:
        out_features, in_features, comp_out, dense = svdllm.target_shapes(probe_model, t)
        r=rank_for_ratio(comp_out, in_features, uniform_ratio)
        if r is None:
            raise RuntimeError(f"ratio gives no savings for {t.name}")
        ranks[t.name]=r
        total_saved += dense - r*(comp_out+in_features)
    exact_target_reduction=total_saved/sum(base_target_params.values())
    print(f"uniform targets={len(targets)} rank examples={list(ranks.items())[:4]}", flush=True)
    print(f"exact saved={total_saved:,} target_reduction={exact_target_reduction:.9f} whole={total_saved/model_params:.9f}", flush=True)

    cache_path=Path(margs.svd_cache) if margs.svd_cache else None
    factor_cache=svdllm.build_svd_cache(probe_model, targets, cache_path, args=margs, tokenizer=probe_tok)
    del probe_model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    model, tokenizer, manifest = svdllm.load_model_with_schedule(margs, schedule, factor_cache)
    ppl, results = svdllm.evaluate(model, tokenizer, margs)
    reductions=svdllm.schedule_reduction(base_target_params, manifest, model_params)
    out={
        'method':'svdllm_uniform_all_targets',
        'plain_json': a.plain_json,
        'matched_greedy_target_reduction': target_reduction,
        'uniform_ratio': uniform_ratio,
        'targets': len(targets),
        'ppl': ppl,
        'results': results,
        'reductions': reductions,
        'rank_set': sorted(set(item['rank'] for item in manifest)),
        'manifest': manifest,
        'cache': margs.svd_cache,
    }
    Path(a.output).write_text(json.dumps(out, indent=2, default=json_default), encoding='utf-8')
    print(f"uniform svdllm ppl={ppl:.6g} reductions={reductions}", flush=True)
    print(f"wrote {a.output}", flush=True)

if __name__=='__main__': main()
