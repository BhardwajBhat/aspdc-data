# moba

Run Hugging Face Mamba2 models and search SVD-style compression schedules for Mamba2 `in_proj.x` and `out_proj` projections using WikiText perplexity.

## Environment

This repo uses `uv` with Python 3.11. The `.venv` was copied from `~/check/.venv`; use `--no-sync` for normal runs so uv does not modify the copied environment unexpectedly.

```bash
uv run --no-sync python main.py --prompt "Mamba is a state space model because" --max-new-tokens 64
uv run --no-sync python main.py --chat
```

If you ever rebuild from scratch, use the newer CUDA toolkit on this machine:

```bash
CUDA_HOME=/usr/local/cuda PATH=/usr/local/cuda/bin:$PATH uv sync
```

## Important scripts

- `main.py` — simple Mamba2-130M generation/chat runner.
- `mamba_test.py` — lm-eval benchmark runner for Mamba2-130M.
- `mamba_svd_search.py` — plain weight-SVD greedy search over Mamba2 `in_proj.x` and `out_proj`.
- `mamba_svdllm_search.py` — SVD-LLM-style activation-whitened SVD search.
- `mamba_asvd_search.py` — ASVD-style activation-aware input scaling search.
- `watch_then_eval_asvd_svdllm.py` — evaluates ASVD and SVD-LLM using the finalized plain-SVD schedule.
- `eval_svdllm_fixed_schedule_only.py` — evaluates SVD-LLM only on projections in a finalized schedule; avoids huge all-target caches.
- `eval_svdllm_uniform_all_targets.py` — evaluates uniform all-target SVD-LLM at a matched compression ratio.
- `benchmark_plain_svd_speed.py` — baseline vs compressed forward-pass speed benchmark.
- `asvd_strs_rank_search.py` — ASVD-paper-style Sensitivity-based Truncation Rank Searching (STRS).

## Mamba2 target details

For `state-spaces/mamba2-130m`:

- 24 layers, 48 total targets.
- `in_proj.x` slice rows detected as `1536:3072`.
- Effective target shapes are about `1536 x 768` and `768 x 1536`.

For `state-spaces/mamba2-2.7b`:

- 64 layers, 128 total targets.
- Effective target shapes are `5120 x 2560` and `2560 x 5120`.
- Model params: `2,702,599,680`.
- Target params: `1,677,721,600`.

Mamba2 `in_proj` order in `mamba-ssm` is `[z0, x0, z, xBC, dt]`. For these checkpoints `d_mlp=0`; `in_proj.x` is the first `d_ssm` rows inside `xBC`.

## Completed Mamba2-2.7B compression results

Final plain-SVD greedy search file:

```text
mamba2_2_7b_inx_out_svd_search.json
```

Metrics with `--eval-limit 10` and `--max-ppl-delta 0.10`:

```text
baseline_ppl:          12.0484
final_ppl:             13.2528
final_delta:           +9.9958%
saved_params:          191,444,480
whole_model_reduction: 7.0837%
target_reduction:      11.4110%
```

Fixed-schedule comparisons on the same 34 selected projections:

```text
Baseline PPL:              12.0484
Plain SVD greedy PPL:       13.2528  (+9.996%)
ASVD fixed alpha=0.5 PPL:   13.1711  (~+9.32%)
SVD-LLM scheduled-only PPL: 12.8454  (~+6.61%)
```

Uniform all-target SVD-LLM matched to the greedy target reduction was worse:

```text
uniform storage ratio: 0.885890198
rank for every target: 1511
saved_params:          192,348,160
target_reduction:      11.4648%
whole_model_reduction: 7.1172%
PPL:                   14.1291
```

Runtime benchmark at `seq_len=2048`, `batch_size=1`, `iters=30`:

```text
Baseline:   19,233.7 tok/s, 106.48 ms/iter
Plain SVD:  19,451.5 tok/s, 105.29 ms/iter
Speedup:    1.0113x (+1.13%)
```

## Useful commands

Run/resume the plain SVD greedy search:

```bash
uv run --no-sync python mamba_svd_search.py \
  --model state-spaces/mamba2-2.7b \
  --output mamba2_2_7b_inx_out_svd_search.json \
  --svd-cache mamba2_2_7b_inx_out_svd_cache.pt \
  --eval-limit 10 \
  --eval-batch-size 1 \
  --max-ppl-delta 0.10 \
  --top-k-candidates 8
```

Run fixed-schedule ASVD/SVD-LLM evaluation:

```bash
uv run --no-sync python watch_then_eval_asvd_svdllm.py --no-wait
```

Run only scheduled SVD-LLM factors/eval without writing a large cache:

```bash
uv run --no-sync python eval_svdllm_fixed_schedule_only.py
```

Run uniform all-target SVD-LLM matched to greedy compression:

```bash
uv run --no-sync python eval_svdllm_uniform_all_targets.py
```

Run/resume ASVD STRS rank search:

```bash
uv run --no-sync python asvd_strs_rank_search.py --resume
```

Check ASVD STRS progress:

```bash
python - <<'PY'
import json
s=json.load(open('mamba2_2_7b_asvd_strs_state.json'))
rec=s.get('records', [])
print('records:', len(rec), '/ 1152', f'({100*len(rec)/1152:.1f}%)')
print('baseline_ppl:', s.get('baseline_ppl'))
if rec:
    r=rec[-1]
    print('last:', r.get('target'), 'ratio=', r.get('ratio'), 'ppl=', r.get('ppl'), 'sens=', r.get('sensitivity'))
PY
```

## Notes

- Avoid writing an all-target SVD-LLM cache for 2.7B unless disk usage is intentional; it can be tens of GB. Prefer scheduled-only/no-disk-cache evaluation.
- Current WikiText evaluations often use `--eval-limit 10`, so PPL is noisy/small-sample. Final schedules should be re-evaluated with larger or full WikiText.
- Current low-rank module implementation gives only a small runtime speedup because compression is about 7% of the whole model and replacement adds extra matmul/slicing overhead.
