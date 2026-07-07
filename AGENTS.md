# AGENTS.md

## Project

Workspace: `/home/bhardwaj/software/moba`

Goal: run Hugging Face Mamba2 models and search SVD-style compression schedules for Mamba2 `in_proj.x` and `out_proj` projections using WikiText perplexity.

Python environment:

- Uses `uv`
- `.venv` was copied from `~/check/.venv`
- Python 3.11
- Use `uv run --no-sync ...` to avoid uv changing the copied environment unless intentionally syncing.

## Important files

### Model running / eval

- `main.py` — simple Mamba2-130M generation/chat runner.
- `mamba_test.py` — lm-eval benchmark runner for Mamba2-130M.

### Compression search scripts

- `mamba_svd_search.py`
  - Plain weight SVD greedy search.
  - Targets Mamba2 `in_proj.x` slice and `out_proj`.
  - Supports SVD factor cache, top-k smart candidate search, resume, and PPL-delta stopping.

- `mamba_svdllm_search.py`
  - SVD-LLM-style activation-whitened SVD search.
  - No fine-tuning step.
  - Uses calibration activations from WikiText train.
  - Extra flags: `--calib-samples`, `--calib-seq-len`, `--calib-batch-size`, `--damp`.

- `mamba_asvd_search.py`
  - ASVD-style activation-aware input scaling search.
  - Uses `scale = mean(abs(X)) ** alpha`, then SVD of `W * scale` and folds inverse scale into down projection.
  - Extra flags: `--calib-samples`, `--calib-seq-len`, `--calib-batch-size`, `--alpha`, `--scale-eps`.

- `watch_then_eval_asvd_svdllm.py`
  - Watches the current plain SVD run.
  - After it completes, loads the finalized `final_schedule` and evaluates ASVD and SVD-LLM using the same schedule.

- `eval_svdllm_fixed_schedule_only.py`
  - Evaluates SVD-LLM only on projections present in the finalized plain-SVD schedule.
  - Created because the original watcher built SVD-LLM factors for all 128 targets and tried to write a huge cache.
  - Defaults to no on-disk cache.

- `eval_svdllm_uniform_all_targets.py`
  - Evaluates SVD-LLM with equal compression on every Mamba2 `in_proj.x` and `out_proj` target.
  - Uniform ratio is chosen to match the greedy search target reduction.
  - Defaults to no on-disk cache.

- `benchmark_plain_svd_speed.py`
  - Forward-pass speed benchmark comparing baseline vs plain-SVD compressed model.

- `asvd_strs_rank_search.py`
  - ASVD-paper-style Sensitivity-based Truncation Rank Searching (STRS) for Mamba2 targets.
  - Builds ASVD factors, probes each `(target, ratio)` by temporarily compressing one target, records WikiText PPL sensitivity, then binary-searches a sensitivity cutoff to match a parameter target.
  - Checkpoints to `mamba2_2_7b_asvd_strs_state.json` after every probe and supports `--resume`.

## Current long-running jobs

### ASVD STRS rank search

Running in `zmx` session:

```text
asvdstrs
```

Command:

```bash
uv run --no-sync python asvd_strs_rank_search.py --resume > asvd_strs_rank_search.log 2>&1
```

Check:

```bash
zmx history asvdstrs | tail -100
tail -f asvd_strs_rank_search.log
```

State/checkpoint:

```text
mamba2_2_7b_asvd_strs_state.json
```

Final output after complete:

```text
mamba2_2_7b_asvd_strs_eval.json
```

Status around Sun Jul 5 23:57:24 2026:

```text
baseline_ppl: 12.0469583638002
records/probes complete: 646 / 1152 (56.1%)
current probe: 647 / 1152, layer35.out_proj ratio=0.8
ASVD factors: 128 / 128 done
final_schedule: not selected yet
final eval: not started
```

The run probes `128 targets * 9 ratios = 1152` one-target PPL evals. It is expected to be slow but resumable.

### Plain SVD 2.7B search — completed

Was running in `zmx` session:

```bash
zmx history mamba27 | tail -100
zmx tail mamba27
```

Session name:

```text
mamba27
```

Command:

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

Partial results file:

```text
mamba2_2_7b_inx_out_svd_search.json
```

SVD cache:

```text
mamba2_2_7b_inx_out_svd_cache.pt
```

### Watcher/post-eval job — completed/failed during SVD-LLM cache write

Was running in `zmx` session:

```text
mamba27post
```

Check:

```bash
zmx history mamba27post | tail -100
tail -f watch_then_eval_asvd_svdllm.log
```

It waited for `mamba27` to complete, then evaluated ASVD and attempted SVD-LLM with the finalized plain-SVD schedule. The ASVD result completed, but SVD-LLM failed while writing a huge all-target cache.

Final output:

```text
mamba2_2_7b_fixed_schedule_asvd_svdllm_eval.json
```

## Completed 2.7B results

### Final plain-SVD greedy search

Final file:

```text
mamba2_2_7b_inx_out_svd_search.json
```

Metrics:

```text
baseline_ppl: 12.0484
final_ppl: 13.2528
final_delta: +9.9958%
saved_params: 191,444,480
whole_model_reduction: 7.0837%
target_reduction: 11.4110%
stopped near max_ppl_delta=0.10
```

Final selected projections:

```text
layer1.in_proj.x      ratio=0.2
layer2.in_proj.x      ratio=0.7
layer2.out_proj       ratio=0.9
layer3.in_proj.x      ratio=0.5
layer3.out_proj       ratio=0.9
layer4.in_proj.x      ratio=0.5
layer4.out_proj       ratio=0.9
layer9.out_proj       ratio=0.4
layer10.in_proj.x     ratio=0.3
layer10.out_proj      ratio=0.8
layer11.out_proj      ratio=0.6
layer18.in_proj.x     ratio=0.6
layer20.in_proj.x     ratio=0.5
layer24.in_proj.x     ratio=0.8
layer24.out_proj      ratio=0.9
layer25.in_proj.x     ratio=0.4
layer26.out_proj      ratio=0.6
layer27.in_proj.x     ratio=0.6
layer30.in_proj.x     ratio=0.5
layer31.in_proj.x     ratio=0.6
layer36.in_proj.x     ratio=0.6
layer37.in_proj.x     ratio=0.7
layer39.in_proj.x     ratio=0.8
layer41.in_proj.x     ratio=0.8
layer45.in_proj.x     ratio=0.8
layer46.in_proj.x     ratio=0.8
layer47.in_proj.x     ratio=0.8
layer49.in_proj.x     ratio=0.8
layer50.in_proj.x     ratio=0.8
layer51.in_proj.x     ratio=0.9
layer52.in_proj.x     ratio=0.8
layer53.in_proj.x     ratio=0.5
layer55.in_proj.x     ratio=0.6
layer57.in_proj.x     ratio=0.8
```

Selected layer numbers:

```text
[1, 2, 3, 4, 9, 10, 11, 18, 20, 24, 25, 26, 27, 30, 31, 36, 37, 39, 41, 45, 46, 47, 49, 50, 51, 52, 53, 55, 57]
```

### Fixed greedy schedule comparisons

File:

```text
mamba2_2_7b_fixed_schedule_asvd_svdllm_eval.json
```

Results on the same final greedy 34-projection schedule:

```text
Baseline PPL:                 12.0484
Plain SVD greedy PPL:          13.2528  (+9.996%)
ASVD fixed alpha=0.5 PPL:      13.1711  (~+9.32%)
SVD-LLM scheduled-only PPL:    12.8454  (~+6.61%)
```

SVD-LLM scheduled-only was run with `eval_svdllm_fixed_schedule_only.py`. It built factors for only the 34 scheduled projections and used no disk cache. This was necessary because the earlier watcher tried to cache all 128 targets and filled disk.

### Uniform all-target SVD-LLM comparison

File:

```text
mamba2_2_7b_uniform_all_targets_svdllm_eval.json
```

Uniform SVD-LLM compressed all 128 `in_proj.x`/`out_proj` targets at one ratio chosen to match the greedy target reduction.

```text
uniform storage ratio: 0.885890198
rank for every target: 1511
saved_params: 192,348,160
target_reduction: 11.4648%
whole_model_reduction: 7.1172%
PPL: 14.1291
```

This is much worse than SVD-LLM on the searched/greedy schedule (`12.8454`) at about the same compression.

### Runtime speed benchmark

File:

```text
plain_svd_speed_benchmark.json
```

Settings:

```text
seq_len: 2048
batch_size: 1
warmup: 5
iters: 30
```

Results:

```text
Baseline:   19,233.7 tok/s, 106.48 ms/iter
Plain SVD:  19,451.5 tok/s, 105.29 ms/iter
Speedup:    1.0113x (+1.13%)
```

Conclusion: current low-rank module implementation gives only tiny runtime speedup; low-rank replacement adds extra matmuls/slicing overhead and compression is ~7% whole-model.

## Mamba2 target details

For Mamba2-130M:

- 24 layers
- 48 targets total
- `in_proj.x` slice rows were detected as `1536:3072`
- effective target shapes around `1536 x 768` and `768 x 1536`
- 90% storage ratio rank was about `460`

For Mamba2-2.7B:

- 64 layers
- 128 targets total
- effective target shapes are `5120 x 2560` and `2560 x 5120`
- Model params: `2,702,599,680`
- Target params: `1,677,721,600`

Mamba2 `in_proj` order in `mamba-ssm`:

```text
[z0, x0, z, xBC, dt]
```

For these checkpoints `d_mlp=0`; `in_proj.x` is the first `d_ssm` rows inside `xBC`.

## Search behavior

The current plain search is smart/top-k greedy:

- Flag: `--top-k-candidates 8`
- Default: `--revisit-margin 0.02`
- Default: `--full-sweep-every 0`

Each greedy step:

1. Builds next candidate for each target.
2. Skips candidates already tried in the current step.
3. Skips previously bad candidates unless their previous PPL is within `current_ppl * (1 + revisit_margin)`.
4. Sorts never-tried candidates first, then lowest previous PPL.
5. Evaluates only top K candidates.
6. Accepts the candidate with lowest WikiText PPL unless `--max-ppl-delta` would be exceeded.

`--max-ppl-delta 0.10` means stop before accepting a candidate with more than +10% WikiText PPL increase from baseline.

## Useful commands

Check current selected layers:

```bash
python - <<'PY'
import json, re
s=json.load(open('mamba2_2_7b_inx_out_svd_search.json'))
print('baseline_ppl:', s.get('baseline_ppl'))
print('final_ppl:', s.get('final_ppl'))
print('final_delta:', (s.get('final_relative_delta') or 0)*100)
print('reductions:', s.get('final_reductions'))
for k,v in sorted((s.get('final_schedule') or {}).items(), key=lambda kv: int(re.match(r'layer(\d+)', kv[0]).group(1))):
    print(k, v)
PY
```

Check zmx sessions:

```bash
zmx list
zmx history mamba27 | tail -100
zmx history mamba27post | tail -100
```

Run fixed schedule ASVD/SVD-LLM immediately without waiting:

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

Run/resume ASVD STRS paper-style rank search:

```bash
uv run --no-sync python asvd_strs_rank_search.py --resume
```

Check ASVD STRS progress:

```bash
python - <<'PY'
import json, os, re, time
s=json.load(open('mamba2_2_7b_asvd_strs_state.json'))
rec=s.get('records', [])
print('records:', len(rec), '/ 1152', f'({100*len(rec)/1152:.1f}%)')
print('baseline_ppl:', s.get('baseline_ppl'))
if rec:
    r=rec[-1]
    print('last:', r.get('target'), 'ratio=', r.get('ratio'), 'ppl=', r.get('ppl'), 'sens=', r.get('sensitivity'))
PY
```

## Notes / observations

- SVD-LLM cache can be huge if built for all 128 targets. A failed all-target cache write created `mamba2_2_7b_inx_out_svdllm_fixed_cache.pt` at ~29G and failed due to disk full; it was deleted. Prefer scheduled-only/no-disk-cache scripts unless a cache is intentionally needed.
- ASVD paper STRS (Sec. 3.4 / App. A.4) probes `(layer, truncation rank, sensitivity)` for ratios `0.1..0.9`, sorts by sensitivity, then binary-searches a cutoff to meet either a parameter target or performance target. Our `asvd_strs_rank_search.py` uses the parameter target from the greedy SVD run (`191,444,480` saved params).
- STRS as implemented here is not necessarily faster than the greedy search: `128 * 9 = 1152` one-target PPL evals, though it is resumable.
- Mamba2-2.7B is much easier to compress than Mamba2-130M in these runs.
- 130M reached large PPL increases around ~1% whole-model reduction.
- 2.7B has reached several percent whole-model reduction with much smaller PPL increase.
- Current eval uses `--eval-limit 10`, so PPL is noisy/small-sample. Final schedules should be re-evaluated with larger/full WikiText.
- Current 2.7B run uses only around 6GB GPU memory according to user observation; speed bottleneck is not VRAM but repeated model loading/eval/search overhead.
