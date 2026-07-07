#!/usr/bin/env python3
from __future__ import annotations

import argparse, json, time, gc
from pathlib import Path
from types import SimpleNamespace

import torch
import mamba_svd_search as svd


def make_args(a):
    return SimpleNamespace(
        model=a.model, tokenizer=a.tokenizer, device=a.device, dtype=a.dtype,
        eval_limit=10, eval_batch_size=1, max_length=a.seq_len,
        ratio_step=0.10, min_ratio=0.10, target_reduction=1.0,
        max_ppl_delta=None, max_steps=1, top_k_candidates=0,
        revisit_margin=-1, full_sweep_every=0, output="", svd_cache=a.svd_cache,
        resume=False, use_mem_eff_path=a.use_mem_eff_path,
    )


def sync():
    if torch.cuda.is_available(): torch.cuda.synchronize()


def bench_model(model, vocab_size, device, batch_size, seq_len, warmup, iters):
    # fixed random inputs to avoid measuring CPU randint inside timing
    inputs = [torch.randint(0, vocab_size, (batch_size, seq_len), device=device, dtype=torch.long) for _ in range(max(iters, warmup))]
    with torch.inference_mode():
        for i in range(warmup):
            model(inputs[i % len(inputs)])
        sync()
        t0 = time.perf_counter()
        for i in range(iters):
            model(inputs[i % len(inputs)])
        sync()
        t = time.perf_counter() - t0
    toks = batch_size * seq_len * iters
    return {"seconds": t, "iters": iters, "tokens": toks, "tok_per_s": toks / t, "ms_per_iter": 1000*t/iters}


def free_model(model):
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        torch.cuda.ipc_collect()


def main():
    p=argparse.ArgumentParser()
    p.add_argument('--plain-json', default='mamba2_2_7b_inx_out_svd_search.json')
    p.add_argument('--svd-cache', default='mamba2_2_7b_inx_out_svd_cache.pt')
    p.add_argument('--model', default='state-spaces/mamba2-2.7b')
    p.add_argument('--tokenizer', default='EleutherAI/gpt-neox-20b')
    p.add_argument('--device', default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--dtype', choices=('float16','bfloat16','float32'), default='float16')
    p.add_argument('--seq-len', type=int, default=2048)
    p.add_argument('--batch-size', type=int, default=1)
    p.add_argument('--warmup', type=int, default=5)
    p.add_argument('--iters', type=int, default=30)
    p.add_argument('--use-mem-eff-path', action='store_true')
    p.add_argument('--output', default='plain_svd_speed_benchmark.json')
    a=p.parse_args()
    margs=make_args(a)

    state=json.loads(Path(a.plain_json).read_text())
    schedule={str(k): float(v) for k,v in state['final_schedule'].items()}
    print(f"schedule projections: {len(schedule)}", flush=True)

    print('Loading baseline...', flush=True)
    base, tok = svd.load_base_model(margs)
    vocab = len(tok)
    base_res=bench_model(base, vocab, a.device, a.batch_size, a.seq_len, a.warmup, a.iters)
    print('baseline', base_res, flush=True)
    free_model(base)

    print('Loading SVD cache...', flush=True)
    cache=torch.load(a.svd_cache, map_location='cpu')
    print('Loading compressed plain-SVD model...', flush=True)
    comp, tok2, manifest = svd.load_model_with_schedule(margs, schedule, cache)
    comp_res=bench_model(comp, len(tok2), a.device, a.batch_size, a.seq_len, a.warmup, a.iters)
    print('plain_svd', comp_res, flush=True)
    speedup=comp_res['tok_per_s']/base_res['tok_per_s']
    out={
        'seq_len': a.seq_len, 'batch_size': a.batch_size, 'warmup': a.warmup, 'iters': a.iters,
        'use_mem_eff_path': a.use_mem_eff_path,
        'baseline': base_res, 'plain_svd': comp_res,
        'speedup_ratio': speedup, 'speedup_pct': (speedup-1)*100,
        'schedule_projections': len(schedule), 'manifest': manifest,
    }
    Path(a.output).write_text(json.dumps(out, indent=2), encoding='utf-8')
    print(f"speedup_ratio={speedup:.4f} speedup_pct={(speedup-1)*100:.2f}%", flush=True)
    print(f"wrote {a.output}", flush=True)

if __name__ == '__main__': main()
