#!/usr/bin/env python3
"""ASVD STRS-style sensitivity-based truncation-rank search for Mamba2 targets.

Implements the rank-search idea from ASVD Sec. 3.4/A.4 for Mamba2
`in_proj.x` and `out_proj` targets:
  1. Build ASVD factors for all targets.
  2. For every target and candidate parameter ratio, compress only that target
     and measure calibration WikiText PPL sensitivity.
  3. Sort target-ratio tuples by sensitivity and choose the most aggressive
     per-target ranks whose sensitivity is below a binary-searched cutoff to
     match a target parameter budget.
  4. Evaluate the final rank schedule.

The sensitivity table is checkpointed after every probe so the long run can be
resumed with --resume.
"""
from __future__ import annotations

import argparse, gc, json, math, time
from pathlib import Path
from types import SimpleNamespace

import torch
import mamba_asvd_search as asvd


def json_default(v):
    if hasattr(v, "item"):
        return v.item()
    if isinstance(v, set):
        return sorted(v)
    return str(v)


def make_args(a):
    return SimpleNamespace(
        model=a.model, tokenizer=a.tokenizer, device=a.device, dtype=a.dtype,
        eval_limit=a.eval_limit, eval_batch_size=a.eval_batch_size, max_length=a.max_length,
        ratio_step=0.10, min_ratio=0.10, target_reduction=1.0, max_ppl_delta=None,
        max_steps=1, top_k_candidates=0, revisit_margin=-1, full_sweep_every=0,
        output=a.output, svd_cache=a.asvd_cache, resume=False,
        use_mem_eff_path=a.use_mem_eff_path,
        calib_samples=a.calib_samples, calib_seq_len=a.calib_seq_len,
        calib_batch_size=a.calib_batch_size, alpha=a.alpha, scale_eps=a.scale_eps,
    )


def parse_ratios(s: str) -> list[float]:
    vals = [float(x) for x in s.split(',') if x.strip()]
    return sorted(set(round(x, 10) for x in vals))


def compressed_params_for(target, ratio, model):
    _out, in_features, comp_out, dense = asvd.target_shapes(model, target)
    rank = asvd.rank_for_param_ratio(comp_out, in_features, ratio)
    if rank is None:
        return None
    return rank, rank * (comp_out + in_features), dense


def save_state(path: Path, state: dict):
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(state, indent=2, default=json_default), encoding='utf-8')
    tmp.replace(path)


def eval_single_target_inplace(model, tokenizer, args, target, ratio, factor_cache):
    original = asvd.get_module(model, target.module_path)
    try:
        manifest = asvd.apply_target_svd(model, target, ratio, factor_cache)
        ppl, results = asvd.evaluate(model, tokenizer, args)
        return ppl, results, manifest
    finally:
        asvd.set_module(model, target.module_path, original)
        model.eval()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def choose_schedule(records: list[dict], targets: list, base_target_params: dict, model_params: int, target_saved: int):
    """Choose ranks by sensitivity cutoff.

    Candidate tuples are sorted from least to most sensitive.  For a cutoff i,
    tuples <= i are allowed; each target receives the smallest-rank/most-saved
    allowed tuple for that target.  Binary search finds the smallest cutoff that
    reaches target_saved.  This is the monotone version of ASVD STRS for a
    parameter target.
    """
    usable = [r for r in records if r.get('ppl') is not None and r.get('rank') is not None]
    usable.sort(key=lambda r: (float(r['sensitivity']), int(r['rank']), r['target']))
    target_names = [t.name for t in targets]

    def sched_for(idx: int):
        best = {}
        for r in usable[: idx + 1]:
            name = r['target']
            # keep most aggressive allowed candidate for each target
            if name not in best or int(r['compressed_params']) < int(best[name]['compressed_params']):
                best[name] = r
        saved = sum(int(x['dense_params']) - int(x['compressed_params']) for x in best.values())
        schedule = {name: float(rec['ratio']) for name, rec in best.items()}
        return schedule, saved, best

    if not usable:
        return {}, 0, {}, None
    full_schedule, full_saved, full_best = sched_for(len(usable) - 1)
    if full_saved < target_saved:
        return full_schedule, full_saved, full_best, len(usable) - 1

    lo, hi = 0, len(usable) - 1
    while lo < hi:
        mid = (lo + hi) // 2
        _s, saved, _b = sched_for(mid)
        if saved >= target_saved:
            hi = mid
        else:
            lo = mid + 1
    schedule, saved, best = sched_for(lo)
    return schedule, saved, best, lo


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plain-json', default='mamba2_2_7b_inx_out_svd_search.json')
    p.add_argument('--output', default='mamba2_2_7b_asvd_strs_eval.json')
    p.add_argument('--state', default='mamba2_2_7b_asvd_strs_state.json')
    p.add_argument('--model', default='state-spaces/mamba2-2.7b')
    p.add_argument('--tokenizer', default='EleutherAI/gpt-neox-20b')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', choices=('float16','bfloat16','float32'), default='float16')
    p.add_argument('--eval-limit', type=float, default=10, help='Calibration/eval WikiText limit for each probe')
    p.add_argument('--eval-batch-size', type=int, default=1)
    p.add_argument('--max-length', type=int, default=2048)
    p.add_argument('--calib-samples', type=int, default=64)
    p.add_argument('--calib-seq-len', type=int, default=1024)
    p.add_argument('--calib-batch-size', type=int, default=1)
    p.add_argument('--alpha', type=float, default=0.5)
    p.add_argument('--scale-eps', type=float, default=1e-6)
    p.add_argument('--ratios', default='0.1,0.2,0.3,0.4,0.5,0.6,0.7,0.8,0.9')
    p.add_argument('--asvd-cache', default='', help='Optional ASVD factor cache. Empty disables disk cache.')
    p.add_argument('--resume', action='store_true')
    p.add_argument('--use-mem-eff-path', action='store_true')
    a=p.parse_args()
    margs=make_args(a)
    ratios=parse_ratios(a.ratios)
    state_path=Path(a.state)

    plain=json.loads(Path(a.plain_json).read_text())
    target_saved=int(plain['final_reductions']['saved_params'])
    print(f"STRS target saved params from greedy search: {target_saved:,}", flush=True)
    print(f"candidate ratios: {ratios}", flush=True)

    if a.resume and state_path.exists():
        state=json.loads(state_path.read_text())
        records=state.get('records', [])
        baseline_ppl=state.get('baseline_ppl')
        print(f"Resuming {len(records)} sensitivity records from {state_path}", flush=True)
    else:
        state={'records': [], 'started_at': time.ctime(), 'ratios': ratios, 'plain_json': a.plain_json}
        records=[]
        baseline_ppl=None

    done={(r['target'], float(r['ratio'])) for r in records}

    model, tokenizer = asvd.load_base_model(margs)
    targets=asvd.build_targets(model)
    model_params=asvd.total_params(model)
    base_target_params={t.name: asvd.target_shapes(model,t)[3] for t in targets}
    state.update({'model_params': model_params, 'target_original_params': sum(base_target_params.values())})

    cache_path=Path(a.asvd_cache) if a.asvd_cache else None
    factor_cache=asvd.build_svd_cache(model, targets, cache_path, args=margs, tokenizer=tokenizer)

    if baseline_ppl is None:
        print('Evaluating baseline calibration PPL...', flush=True)
        baseline_ppl, baseline_results = asvd.evaluate(model, tokenizer, margs)
        state['baseline_ppl']=baseline_ppl
        state['baseline_results']=baseline_results
        save_state(state_path, state)
    else:
        print(f"Using resumed baseline_ppl={baseline_ppl}", flush=True)

    target_by_name={t.name:t for t in targets}
    total=len(targets)*len(ratios)
    for t in targets:
        for ratio in ratios:
            if (t.name, float(ratio)) in done:
                continue
            cp=compressed_params_for(t, ratio, model)
            if cp is None:
                continue
            rank, comp, dense = cp
            print(f"\nSTRS probe {len(records)+1}/{total}: {t.name} ratio={ratio} rank={rank}", flush=True)
            ppl, _results, manifest = eval_single_target_inplace(model, tokenizer, margs, t, ratio, factor_cache)
            rec={
                'target': t.name, 'layer': t.layer, 'kind': t.kind, 'ratio': ratio,
                'rank': rank, 'ppl': ppl, 'baseline_ppl': baseline_ppl,
                'sensitivity': ppl - baseline_ppl,
                'relative_sensitivity': ppl / baseline_ppl - 1.0,
                'dense_params': dense, 'compressed_params': comp, 'saved_params': dense - comp,
                'manifest': manifest,
            }
            records.append(rec)
            state['records']=records
            state['updated_at']=time.ctime()
            save_state(state_path, state)
            done.add((t.name, float(ratio)))
            gc.collect()

    schedule, saved, best, cutoff = choose_schedule(records, targets, base_target_params, model_params, target_saved)
    print(f"\nChosen STRS schedule entries={len(schedule)} saved={saved:,} cutoff={cutoff}", flush=True)
    print(json.dumps(schedule, indent=2), flush=True)
    state['final_schedule']=schedule
    state['selected_saved_params']=saved
    state['selected_cutoff']=cutoff
    save_state(state_path, state)

    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()

    print('Evaluating final STRS ASVD schedule...', flush=True)
    final_model, final_tok, manifest = asvd.load_model_with_schedule(margs, schedule, factor_cache)
    final_ppl, final_results = asvd.evaluate(final_model, final_tok, margs)
    reductions=asvd.schedule_reduction(base_target_params, manifest, model_params)
    out={
        'method':'asvd_strs', 'plain_json': a.plain_json, 'alpha': a.alpha,
        'ratios': ratios, 'baseline_ppl': baseline_ppl,
        'greedy_target_saved_params': target_saved,
        'final_ppl': final_ppl, 'final_relative_delta': final_ppl / baseline_ppl - 1.0,
        'final_reductions': reductions, 'final_schedule': schedule,
        'selected_cutoff': cutoff, 'selected_saved_params': saved,
        'manifest': manifest, 'results': final_results,
        'state': str(state_path), 'cache': a.asvd_cache,
    }
    Path(a.output).write_text(json.dumps(out, indent=2, default=json_default), encoding='utf-8')
    print(f"ASVD STRS final ppl={final_ppl:.6g} delta={(final_ppl/baseline_ppl-1)*100:.3f}% reductions={reductions}", flush=True)
    print(f"Wrote {a.output}", flush=True)

if __name__=='__main__':
    main()
