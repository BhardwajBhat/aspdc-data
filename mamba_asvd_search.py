#!/usr/bin/env python3
"""Greedy ASVD-style compression search for Mamba2 in_proj.x and out_proj.

Uses activation-aware input-channel scaling before SVD: SVD(W diag(scale)), then folds diag(1/scale) into the down projection.

Search policy:
  1. Measure baseline WikiText word perplexity.
  2. For every layer target (layer N in_proj.x, layer N out_proj), try its next
     compression level (default: 90% of that target's dense parameter count).
  3. Rebuild model with the current accepted schedule + one candidate, run a
     small WikiText eval, and record PPL.
  4. Accept the candidate with the lowest PPL.
  5. Repeat until whole-model parameter reduction reaches --target-reduction.

When a target is reached again, its ratio steps down again: 0.9 -> 0.8 -> ...

Example smoke test:
  uv run --no-sync python mamba_svd_search.py --eval-limit 10 --max-steps 2

Full-ish search:
  uv run --no-sync python mamba_svd_search.py --eval-limit 0.05 --target-reduction 0.10
"""

from __future__ import annotations

import argparse
import json
import math
import re
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn
import transformers.generation as hf_generation
from datasets import load_dataset
from lm_eval import simple_evaluate
from lm_eval.models.huggingface import HFLM
from lm_eval.utils import make_table
from transformers import AutoTokenizer
from transformers.generation.utils import GenerateDecoderOnlyOutput

# Same compatibility shim used in ~/check.
if not hasattr(hf_generation, "GreedySearchDecoderOnlyOutput"):
    hf_generation.GreedySearchDecoderOnlyOutput = GenerateDecoderOnlyOutput
if not hasattr(hf_generation, "SampleDecoderOnlyOutput"):
    hf_generation.SampleDecoderOnlyOutput = GenerateDecoderOnlyOutput

import mamba_ssm.modules.mamba2 as mamba2_module
from mamba_ssm.models.mixer_seq_simple import MambaLMHeadModel

DEFAULT_MODEL = "state-spaces/mamba2-130m"
DEFAULT_TOKENIZER = "EleutherAI/gpt-neox-20b"


class LowRankLinear(nn.Module):
    def __init__(self, in_features: int, out_features: int, rank: int, bias: bool):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.rank = rank
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, out_features, bias=bias)

    @property
    def weight(self) -> nn.Parameter:
        return self.down.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.up(self.down(x))


class SlicedLowRankLinear(nn.Module):
    """Keep prefix/suffix rows dense; replace [row_start:row_end] with low rank."""

    def __init__(
        self,
        in_features: int,
        out_features: int,
        row_start: int,
        row_end: int,
        rank: int,
        bias: bool,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.row_start = row_start
        self.row_end = row_end
        self.rank = rank
        self.prefix_weight = nn.Parameter(torch.empty(row_start, in_features), requires_grad=False)
        self.down = nn.Linear(in_features, rank, bias=False)
        self.up = nn.Linear(rank, row_end - row_start, bias=False)
        self.suffix_weight = nn.Parameter(torch.empty(out_features - row_end, in_features), requires_grad=False)
        if bias:
            self.bias = nn.Parameter(torch.empty(out_features), requires_grad=False)
        else:
            self.register_parameter("bias", None)

    @property
    def weight(self) -> nn.Parameter:
        return self.down.weight

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        pieces = []
        if self.prefix_weight.numel():
            pieces.append(nn.functional.linear(x, self.prefix_weight))
        pieces.append(self.up(self.down(x)))
        if self.suffix_weight.numel():
            pieces.append(nn.functional.linear(x, self.suffix_weight))
        out = torch.cat(pieces, dim=-1)
        if self.bias is not None:
            out = out + self.bias
        return out


@dataclass(frozen=True)
class Target:
    name: str
    layer: int
    kind: str  # in_proj_x or out_proj
    module_path: str
    row_start: int | None = None
    row_end: int | None = None


def torch_dtype(name: str) -> torch.dtype:
    return {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}[name]


def normalize_limit(limit: float | int | None) -> int | float | None:
    if limit is None:
        return None
    if isinstance(limit, int):
        return limit
    if limit >= 1 and limit.is_integer():
        return int(limit)
    return limit


def json_default(value):
    if hasattr(value, "item"):
        return value.item()
    if isinstance(value, set):
        return sorted(value)
    return str(value)


def get_module(model: nn.Module, path: str) -> nn.Module:
    module = model
    for part in path.split("."):
        module = module[int(part)] if part.isdigit() else getattr(module, part)
    return module


def set_module(model: nn.Module, path: str, replacement: nn.Module) -> None:
    parent_path, _, child = path.rpartition(".")
    parent = get_module(model, parent_path) if parent_path else model
    if child.isdigit():
        parent[int(child)] = replacement
    else:
        setattr(parent, child, replacement)


def target_shapes(model: nn.Module, target: Target) -> tuple[int, int, int, int]:
    linear = get_module(model, target.module_path)
    out_features, in_features = linear.weight.shape
    comp_out = out_features if target.row_start is None else target.row_end - target.row_start
    dense = comp_out * in_features
    return out_features, in_features, comp_out, dense


def rank_for_param_ratio(comp_out: int, in_features: int, ratio: float) -> int | None:
    # Low-rank params = rank * (comp_out + in_features). Choose a rank that
    # uses approximately ratio * dense params.
    dense = comp_out * in_features
    rank = math.floor((ratio * dense) / (comp_out + in_features))
    rank = max(1, min(rank, comp_out, in_features))
    if rank * (comp_out + in_features) >= dense:
        return None
    return rank


def calibration_batches(tokenizer, samples: int, seq_len: int, batch_size: int):
    dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")
    token_buffer: list[int] = []
    blocks = []
    for row in dataset:
        text = row["text"]
        if not text.strip():
            continue
        token_buffer.extend(tokenizer.encode(text, add_special_tokens=False))
        while len(token_buffer) >= seq_len:
            blocks.append(token_buffer[:seq_len])
            token_buffer = token_buffer[seq_len:]
            if len(blocks) == samples:
                break
        if len(blocks) == samples:
            break
    if not blocks:
        raise RuntimeError("No calibration blocks were produced.")
    for start in range(0, len(blocks), batch_size):
        yield torch.tensor(blocks[start : start + batch_size], dtype=torch.long)


def collect_activation_scales(model: nn.Module, tokenizer, args: argparse.Namespace, targets: list[Target]) -> dict:
    stats = {}
    for target in targets:
        linear = get_module(model, target.module_path)
        stats[target.name] = {
            "abs_sum": torch.zeros(linear.in_features, dtype=torch.float64),
            "tokens": 0,
        }
    handles = []
    modules: dict[int, tuple[nn.Module, list[str]]] = {}
    for target in targets:
        module = get_module(model, target.module_path)
        modules.setdefault(id(module), (module, []) )[1].append(target.name)
    for _id, (module, names) in modules.items():
        def hook(_module, inputs, _output, names=names):
            x = inputs[0].detach().reshape(-1, inputs[0].shape[-1]).float().abs()
            abs_sum = x.sum(dim=0).cpu().to(torch.float64)
            for name in names:
                stats[name]["abs_sum"].add_(abs_sum)
                stats[name]["tokens"] += x.shape[0]
        handles.append(module.register_forward_hook(hook))
    model.eval()
    with torch.no_grad():
        for i, input_ids in enumerate(
            calibration_batches(tokenizer, args.calib_samples, args.calib_seq_len, args.calib_batch_size),
            start=1,
        ):
            model(input_ids.to(args.device))
            print(f"calibration batch {i} complete", flush=True)
    for handle in handles:
        handle.remove()
    scales = {}
    for name, st in stats.items():
        mean_abs = st["abs_sum"] / max(int(st["tokens"]), 1)
        scale = mean_abs.clamp_min(args.scale_eps).pow(args.alpha)
        scale = scale / scale.mean().clamp_min(args.scale_eps)
        scales[name] = scale.contiguous()
    return scales


def compute_asvd_for_target(model: nn.Module, target: Target, scales: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    linear = get_module(model, target.module_path)
    weight = linear.weight.detach()
    if target.row_start is not None and target.row_end is not None:
        weight = weight[target.row_start : target.row_end]
    weight = weight.float().cpu()
    scale = scales[target.name].to(dtype=weight.dtype)
    print(f"Computing ASVD cache for {target.name} shape={tuple(weight.shape)}", flush=True)
    u, s, vh = torch.linalg.svd(weight * scale.unsqueeze(0), full_matrices=False)
    return {"u": u.contiguous(), "s": s.contiguous(), "vh": vh.contiguous(), "scale": scale.contiguous()}


def build_svd_cache(model: nn.Module, targets: list[Target], cache_path: Path | None, args=None, tokenizer=None) -> dict[str, dict[str, torch.Tensor]]:
    if cache_path is not None and cache_path.exists():
        print(f"Loading ASVD cache from {cache_path}", flush=True)
        return torch.load(cache_path, map_location="cpu")
    if args is None or tokenizer is None:
        raise ValueError("ASVD cache build needs args and tokenizer for calibration")
    scales = collect_activation_scales(model, tokenizer, args, targets)
    cache = {target.name: compute_asvd_for_target(model, target, scales) for target in targets}
    if cache_path is not None:
        print(f"Writing ASVD cache to {cache_path}", flush=True)
        torch.save(cache, cache_path)
    return cache


def svd_factors_from_cache(
    factor_cache: dict[str, dict[str, torch.Tensor]], target: Target, rank: int
) -> tuple[torch.Tensor, torch.Tensor]:
    factors = factor_cache[target.name]
    u, s, vh, scale = factors["u"], factors["s"], factors["vh"], factors["scale"]
    down = vh[:rank, :] / scale.unsqueeze(0)
    up = u[:, :rank] * s[:rank].unsqueeze(0)
    return down.contiguous(), up.contiguous()


def apply_target_svd(
    model: nn.Module,
    target: Target,
    ratio: float,
    factor_cache: dict[str, dict[str, torch.Tensor]],
) -> dict:
    linear = get_module(model, target.module_path)
    out_features, in_features, comp_out, dense = target_shapes(model, target)
    rank = rank_for_param_ratio(comp_out, in_features, ratio)
    if rank is None:
        raise ValueError(f"no saving rank for {target.name} at ratio={ratio}")

    down, up = svd_factors_from_cache(factor_cache, target, rank)
    device, dtype = linear.weight.device, linear.weight.dtype

    if target.row_start is None:
        repl = LowRankLinear(in_features, out_features, rank, bias=linear.bias is not None).to(device=device, dtype=dtype)
        repl.down.weight.data.copy_(down.to(device=device, dtype=dtype))
        repl.up.weight.data.copy_(up.to(device=device, dtype=dtype))
        if linear.bias is not None:
            repl.up.bias.data.copy_(linear.bias.data)
        compressed = rank * (out_features + in_features) + (out_features if linear.bias is not None else 0)
    else:
        repl = SlicedLowRankLinear(
            in_features, out_features, target.row_start, target.row_end, rank, bias=linear.bias is not None
        ).to(device=device, dtype=dtype)
        repl.prefix_weight.data.copy_(linear.weight[: target.row_start].data)
        repl.down.weight.data.copy_(down.to(device=device, dtype=dtype))
        repl.up.weight.data.copy_(up.to(device=device, dtype=dtype))
        repl.suffix_weight.data.copy_(linear.weight[target.row_end :].data)
        if linear.bias is not None:
            repl.bias.data.copy_(linear.bias.data)
        compressed = rank * (comp_out + in_features)

    set_module(model, target.module_path, repl)
    return {
        "name": target.name,
        "layer": target.layer,
        "kind": target.kind,
        "ratio": ratio,
        "rank": rank,
        "in_features": in_features,
        "out_features": out_features,
        "compressed_out_features": comp_out,
        "row_start": target.row_start,
        "row_end": target.row_end,
        "original_params": dense,
        "compressed_params": compressed,
        "saved_params": dense - compressed,
    }


def build_targets(model: nn.Module) -> list[Target]:
    targets: list[Target] = []
    for i, layer in enumerate(model.backbone.layers):
        mixer = layer.mixer
        d_ssm = int(mixer.d_ssm)
        # Mamba2 in_proj order in mamba-ssm: [z0, x0, z, xBC, dt]. For this
        # 130M checkpoint d_mlp=0, and x is the first d_ssm rows of xBC.
        d_in_proj = mixer.in_proj.weight.shape[0]
        d_mlp = (d_in_proj - 2 * d_ssm - 2 * mixer.ngroups * mixer.d_state - mixer.nheads) // 2
        row_start = 2 * d_mlp + d_ssm
        row_end = row_start + d_ssm
        targets.append(Target(f"layer{i}.in_proj.x", i, "in_proj_x", f"backbone.layers.{i}.mixer.in_proj", row_start, row_end))
        targets.append(Target(f"layer{i}.out_proj", i, "out_proj", f"backbone.layers.{i}.mixer.out_proj"))
    return targets


def load_base_model(args: argparse.Namespace):
    tokenizer = AutoTokenizer.from_pretrained(args.tokenizer)
    model = MambaLMHeadModel.from_pretrained(args.model, device=args.device, dtype=torch_dtype(args.dtype)).eval()
    if not args.use_mem_eff_path:
        torch.backends.cudnn.enabled = False
        mamba2_module.causal_conv1d_fn = None
        for module in model.modules():
            if hasattr(module, "use_mem_eff_path"):
                module.use_mem_eff_path = False
    model.device = torch.device(args.device)
    return model, tokenizer


def load_model_with_schedule(
    args: argparse.Namespace,
    schedule: dict[str, float],
    factor_cache: dict[str, dict[str, torch.Tensor]],
):
    model, tokenizer = load_base_model(args)
    targets = {t.name: t for t in build_targets(model)}
    manifest = []
    for name, ratio in sorted(schedule.items(), key=lambda kv: (targets[kv[0]].layer, targets[kv[0]].kind)):
        manifest.append(apply_target_svd(model, targets[name], ratio, factor_cache))
    model.eval()
    model.device = torch.device(args.device)
    return model, tokenizer, manifest


def evaluate(model, tokenizer, args: argparse.Namespace) -> tuple[float, dict]:
    lm = HFLM(
        pretrained=model,
        tokenizer=tokenizer,
        backend="causal",
        batch_size=args.eval_batch_size,
        max_length=args.max_length,
        device=args.device,
        dtype=args.dtype,
    )
    results = simple_evaluate(
        model=lm,
        tasks=["wikitext"],
        batch_size=args.eval_batch_size,
        limit=normalize_limit(args.eval_limit),
        bootstrap_iters=0,
        log_samples=False,
    )
    if results is None:
        raise RuntimeError("lm-eval returned no results")
    print(make_table(results), flush=True)
    return float(results["results"]["wikitext"]["word_perplexity,none"]), results


def total_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())


def next_ratio(current: float | None, step: float, min_ratio: float) -> float | None:
    value = 1.0 - step if current is None else current - step
    value = round(value, 10)
    if value < min_ratio:
        return None
    return value


def schedule_reduction(base_target_params: dict[str, int], schedule_manifest: list[dict], model_params: int) -> dict:
    saved = sum(item["saved_params"] for item in schedule_manifest)
    targeted = sum(base_target_params.values())
    return {
        "saved_params": saved,
        "target_original_params": targeted,
        "target_reduction": saved / targeted if targeted else 0.0,
        "whole_model_reduction": saved / model_params,
    }


def candidate_id(candidate: dict) -> tuple[str, float]:
    return candidate["name"], float(candidate["ratio"])


def last_candidate_records(history: list[dict]) -> dict[tuple[str, float], dict]:
    latest = {}
    for record in history:
        candidate = record.get("candidate")
        if candidate is not None:
            latest[candidate_id(candidate)] = record
    return latest


def accepted_ppl_from_history(history: list[dict], baseline_ppl: float) -> float:
    accepted = [record for record in history if record.get("accepted") and record.get("candidate") is not None]
    return float(accepted[-1]["ppl"]) if accepted else baseline_ppl


def select_candidates(
    *,
    targets: list[Target],
    schedule: dict[str, float],
    history: list[dict],
    step: int,
    args: argparse.Namespace,
    current_ppl: float,
) -> list[tuple[Target, float, dict | None]]:
    latest = last_candidate_records(history)
    tried_this_step = {
        candidate_id(record["candidate"])
        for record in history
        if record.get("step") == step and record.get("candidate") is not None
    }
    full_sweep = bool(args.full_sweep_every and step % args.full_sweep_every == 0)
    candidates = []
    skipped_bad = 0
    skipped_tried = 0
    threshold = current_ppl * (1.0 + args.revisit_margin)

    for target in targets:
        ratio = next_ratio(schedule.get(target.name), args.ratio_step, args.min_ratio)
        if ratio is None:
            continue
        cid = (target.name, float(ratio))
        if cid in tried_this_step:
            skipped_tried += 1
            continue
        previous = latest.get(cid)
        if (
            previous is not None
            and not full_sweep
            and args.revisit_margin >= 0
            and float(previous["ppl"]) > threshold
        ):
            skipped_bad += 1
            continue
        candidates.append((target, ratio, previous))

    # Never-tested candidates first, then candidates with best previous PPL.
    candidates.sort(
        key=lambda item: (
            item[2] is not None,
            float("inf") if item[2] is None else float(item[2]["ppl"]),
            item[0].layer,
            item[0].kind,
        )
    )
    if args.top_k_candidates > 0 and not full_sweep:
        candidates = candidates[: args.top_k_candidates]

    print(
        f"Candidate selection: run={len(candidates)} skipped_bad={skipped_bad} "
        f"skipped_already_tried_step={skipped_tried} threshold_ppl={threshold:.6g} "
        f"top_k={args.top_k_candidates} full_sweep={full_sweep}",
        flush=True,
    )
    return candidates


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Greedy SVD search over Mamba2 130M in_proj.x and out_proj")
    p.add_argument("--model", default=DEFAULT_MODEL)
    p.add_argument("--tokenizer", default=DEFAULT_TOKENIZER)
    p.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    p.add_argument("--dtype", choices=("float16", "bfloat16", "float32"), default="float16")
    p.add_argument("--eval-limit", type=float, default=10, help="Use small value/count for search speed; None for full WikiText.")
    p.add_argument("--eval-batch-size", type=int, default=1)
    p.add_argument("--max-length", type=int, default=2048)
    p.add_argument("--ratio-step", type=float, default=0.10)
    p.add_argument("--min-ratio", type=float, default=0.10)
    p.add_argument("--target-reduction", type=float, default=0.10, help="Stop once whole-model params are reduced by this fraction.")
    p.add_argument(
        "--max-ppl-delta",
        type=float,
        default=None,
        help="Stop before accepting a candidate whose PPL increase vs baseline exceeds this fraction, e.g. 0.10 for +10%.",
    )
    p.add_argument("--max-steps", type=int, default=200)
    p.add_argument(
        "--top-k-candidates",
        type=int,
        default=8,
        help="Per greedy step, evaluate only this many candidates after filtering. 0 means all.",
    )
    p.add_argument(
        "--revisit-margin",
        type=float,
        default=0.02,
        help="Skip previously bad candidates until their last PPL is within current_ppl*(1+margin). Use -1 to disable.",
    )
    p.add_argument(
        "--full-sweep-every",
        type=int,
        default=0,
        help="If >0, ignore top-k/filtering every N greedy steps.",
    )
    p.add_argument("--output", default="mamba2_130m_inx_out_asvd_search.json")
    p.add_argument(
        "--svd-cache",
        default="mamba2_130m_inx_out_asvd_cache.pt",
        help="Path for cached ASVD scaled factors. Use empty string to disable disk cache.",
    )
    p.add_argument("--resume", action="store_true")
    p.add_argument("--calib-samples", type=int, default=64)
    p.add_argument("--calib-seq-len", type=int, default=1024)
    p.add_argument("--calib-batch-size", type=int, default=1)
    p.add_argument("--alpha", type=float, default=0.5, help="ASVD activation scale exponent")
    p.add_argument("--scale-eps", type=float, default=1e-6)
    p.add_argument("--use-mem-eff-path", action="store_true")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    output = Path(args.output)

    probe_model, probe_tok = load_base_model(args)
    targets = build_targets(probe_model)
    model_param_count = total_params(probe_model)
    base_target_params = {t.name: target_shapes(probe_model, t)[3] for t in targets}
    print(f"Found {len(targets)} targets; model params={model_param_count:,}", flush=True)
    print(f"Target params={sum(base_target_params.values()):,}", flush=True)
    svd_cache_path = Path(args.svd_cache) if args.svd_cache else None
    factor_cache = build_svd_cache(probe_model, targets, svd_cache_path, args=args, tokenizer=probe_tok)

    if args.resume and output.exists():
        state = json.loads(output.read_text(encoding="utf-8"))
        baseline_ppl = state["baseline_ppl"]
        history = state["history"]
        schedule = dict(state.get("final_schedule", {}))
    else:
        baseline_ppl, baseline_results = evaluate(probe_model, probe_tok, args)
        history = [{"step": 0, "accepted": True, "candidate": None, "ppl": baseline_ppl, "relative_delta": 0.0}]
        schedule = {}
        state = {
            "model": args.model,
            "compression": "asvd_greedy_in_proj_x_out_proj",
            "baseline_ppl": baseline_ppl,
            "baseline_results": baseline_results,
            "model_param_count": model_param_count,
            "base_target_params": base_target_params,
            "history": history,
            "final_schedule": schedule,
            "max_ppl_delta": args.max_ppl_delta,
            "top_k_candidates": args.top_k_candidates,
            "revisit_margin": args.revisit_margin,
        }
        output.write_text(json.dumps(state, indent=2, default=json_default), encoding="utf-8")

    del probe_model
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

    target_by_name = {t.name: t for t in targets}
    start_step = 1 + max((r["step"] for r in history if r.get("accepted")), default=0)

    for step in range(start_step, args.max_steps + 1):
        print(f"\n=== greedy step {step}; current schedule={schedule} ===", flush=True)
        current_ppl = accepted_ppl_from_history(history, baseline_ppl)
        existing_step_records = [
            record
            for record in history
            if record.get("step") == step and record.get("candidate") is not None
        ]
        best_record = min(existing_step_records, key=lambda record: record["ppl"], default=None)
        candidates_to_run = select_candidates(
            targets=targets,
            schedule=schedule,
            history=history,
            step=step,
            args=args,
            current_ppl=current_ppl,
        )

        for t, ratio, previous_record in candidates_to_run:
            trial_schedule = dict(schedule)
            trial_schedule[t.name] = ratio
            candidate = {"name": t.name, "layer": t.layer, "kind": t.kind, "ratio": ratio}
            if previous_record is None:
                print(f"Trying {candidate} (new)", flush=True)
            else:
                print(
                    f"Trying {candidate} (previous ppl={previous_record['ppl']:.6g})",
                    flush=True,
                )

            model, tokenizer, manifest = load_model_with_schedule(args, trial_schedule, factor_cache)
            ppl, results = evaluate(model, tokenizer, args)
            reductions = schedule_reduction(base_target_params, manifest, model_param_count)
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

            state.update(
                {
                    "model": args.model,
                    "compression": "asvd_greedy_in_proj_x_out_proj",
                    "baseline_ppl": baseline_ppl,
                    "model_param_count": model_param_count,
                    "base_target_params": base_target_params,
                    "history": history,
                    "final_schedule": schedule,
                    "max_ppl_delta": args.max_ppl_delta,
                    "top_k_candidates": args.top_k_candidates,
                    "revisit_margin": args.revisit_margin,
                }
            )
            output.write_text(json.dumps(state, indent=2, default=json_default), encoding="utf-8")

        if best_record is None:
            print("No more candidates passed the top-k/revisit filter.", flush=True)
            break

        if args.max_ppl_delta is not None and best_record["relative_delta"] > args.max_ppl_delta:
            print(
                f"Best candidate {best_record['candidate']} has delta={best_record['relative_delta']:.4%}, "
                f"exceeding --max-ppl-delta={args.max_ppl_delta:.4%}; stopping before accepting it.",
                flush=True,
            )
            state["stopped_reason"] = "max_ppl_delta"
            state["rejected_best_candidate"] = best_record
            output.write_text(json.dumps(state, indent=2, default=json_default), encoding="utf-8")
            break

        best_record["accepted"] = True
        schedule = dict(best_record["schedule"])
        state["final_schedule"] = schedule
        state["final_ppl"] = best_record["ppl"]
        state["final_relative_delta"] = best_record["relative_delta"]
        state["final_reductions"] = best_record["reductions"]
        state["final_manifest"] = best_record["manifest"]
        output.write_text(json.dumps(state, indent=2, default=json_default), encoding="utf-8")

        print(
            f"ACCEPTED {best_record['candidate']} ppl={best_record['ppl']:.6g} "
            f"delta={best_record['relative_delta']:.4%} "
            f"whole_reduction={best_record['reductions']['whole_model_reduction']:.4%}",
            flush=True,
        )
        if best_record["reductions"]["whole_model_reduction"] >= args.target_reduction:
            print(f"Reached target whole-model reduction {args.target_reduction:.2%}", flush=True)
            break

    print(f"Wrote search state to {output}", flush=True)


if __name__ == "__main__":
    main()
