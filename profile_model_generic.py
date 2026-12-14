#!/usr/bin/env python3
"""Generic Architecture-Aware Profiler for ANY Halo SFT or Offline GRPO Target.

Generalizes `profile_61102607_dual.py` across all Halo model families (Mistral-Small-4
MLA+MoE EP8, Inkling-2-Mini LoRA, Nemotron-H, Gemma-4, GPT-OSS, Qwen3, Muse-Glimmer,
etc.) without modifying the Halo repository.

Attaches a lightweight `TrainerCallback` to `DistributedSFTTrainer` or
`OfflineGRPOTrainer`, warms up for `--warmup-steps` (default 8) steady-state steps,
and profiles ONE steady-state step with `torch.profiler.profile([CPU, CUDA])`.

Features:
- Architecture-aware 16-bucket GPU kernel classifier (`attention_sdpa_flex`,
  `mla_rope_scaled_query`, `moe_grouped_mm_2d3d`, `moe_permute_router`,
  `deepep_all2all`, `shared_expert`, `attnres_msggate`, `shortconv`, `liger_flce`,
  `grpo_logprobs`, `gemm_linear`, `norm`, `loss_ce`, `optimizer_adam`,
  `elementwise_copy`, `other`).
- Cleanly filters Kineto range wrappers (`ep.*`, `ProfilerStep`, `autograd::`) so
  CUDA kernel time is never double-counted.
- Multi-rank (`torchrun`) safe: profiles and writes `--out-json` on rank 0 only.
"""
from __future__ import annotations

import argparse
import json
import os
import runpy
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

ORDERED_BUCKETS: tuple[str, ...] = (
    "attention_sdpa_flex",
    "mla_rope_scaled_query",
    "moe_grouped_mm_2d3d",
    "moe_permute_router",
    "deepep_all2all",
    "shared_expert",
    "attnres_msggate",
    "shortconv",
    "liger_flce",
    "grpo_logprobs",
    "gemm_linear",
    "norm",
    "loss_ce",
    "optimizer_adam",
    "elementwise_copy",
    "other",
)

_CUDA_WRAPPER_PREFIXES: tuple[str, ...] = (
    "ep.",
    "ProfilerStep",
    "autograd::",
)


def _is_wrapper_cuda_event(name: str) -> bool:
    """True for Kineto record_function/NVTX annotation wrappers that overlap real CUDA kernels."""
    return name.startswith(_CUDA_WRAPPER_PREFIXES)


def _classify_gpu_kernel(name: str) -> str:
    """Classify a CUDA kernel into one of the 16 architecture-aware buckets."""
    kl = name.lower()

    if any(
        k in kl
        for k in (
            "deepep",
            "intranode::",
            "internode::",
            "all2all",
            "alltoall",
            "nccldevkernel",
            "ncclkernel",
            "nvshmem",
            "p2p_comm",
        )
    ):
        return "deepep_all2all"

    if any(
        k in kl
        for k in (
            "_rope_assembly",
            "_scale_query",
            "scaled_query",
            "interleaved_rope",
            "rotary_pos_emb",
            "apply_rotary",
            "rope_fwd",
            "rope_bwd",
        )
    ):
        return "mla_rope_scaled_query"

    if any(k in kl for k in ("flex_attention", "flash_", "fmha", "sdpa", "efficient_attention", "cudnn_sdpa")):
        return "attention_sdpa_flex"

    if "shared_expert" in kl:
        return "shared_expert"

    if any(
        k in kl
        for k in (
            "grouped_mm_2d3d",
            "grouped_mm",
            "grouped_gemm",
            "triton_grouped_mm",
            "deepgemm",
            "_glu_fwd_kernel",
            "_glu_bwd_kernel",
            "_grouped_activation_bwd_kernel",
        )
    ):
        return "moe_grouped_mm_2d3d"

    if any(
        k in kl
        for k in (
            "attn_res",
            "attention_residual",
            "message_gate",
            "_msg_gate_proj_combine",
            "sink_epilogue",
        )
    ):
        return "attnres_msggate"

    if any(
        k in kl
        for k in (
            "short_conv",
            "causal_conv1d",
            "dynamic_short",
            "conv1d",
            "depthwise",
            "mamba",
            "selective_scan",
            "ssd_chunk",
        )
    ):
        return "shortconv"

    if any(
        k in kl
        for k in (
            "liger_cross_entropy",
            "fused_linear_cross_entropy",
            "_flce_",
            "liger_rms_norm",
            "liger_swiglu",
            "liger_geglu",
            "liger_rope",
        )
    ):
        return "liger_flce"

    if any(
        k in kl
        for k in (
            "chunked_head_logprobs",
            "selective_log_softmax",
            "head_logprobs",
            "offline_token_objective",
            "_forward_tile",
            "_backward_tile",
        )
    ):
        return "grpo_logprobs"

    if any(
        k in kl
        for k in (
            "permute",
            "unpermute",
            "routing",
            "topk",
            "histogram",
            "radixsort",
            "radix_sort",
            "moe_",
            "expert",
            "_gather_reduce",
            "_place_kernel",
            "_scan_kernel",
        )
    ):
        return "moe_permute_router"

    if any(k in kl for k in ("rmsnorm", "rms_norm", "layer_norm", "dual_rmsnorm", "group_norm")):
        return "norm"

    if any(k in kl for k in ("cross_entropy", "softcap", "nll", "log_softmax", "chunked_ce")):
        return "loss_ce"

    if any(k in kl for k in ("adam", "multi_tensor_l2norm", "multi_tensor_scale", "foreach_", "muon")):
        return "optimizer_adam"

    if any(k in kl for k in ("gemm", "cutlass", "cublas", "nvjet", "splitk", "xmma", "matmul", "bmm")):
        return "gemm_linear"

    if any(
        k in kl
        for k in (
            "elementwise",
            "memcpy",
            "memset",
            "copy",
            "catarray",
            "index_",
            "indexselect",
            "reduce_kernel",
            "softmax",
            "fill",
            "scatter",
            "gather",
            "transpose",
            "flip",
            "triu",
            "tril",
            "silu",
            "gelu",
            "direct_copy",
            "distribution",
            "rng",
            "cast",
        )
    ):
        return "elementwise_copy"

    return "other"


def _detect_model_family(config_rel: str, cfg_text: str) -> str:
    hay = f"{config_rel}\n{cfg_text}".lower()
    checks = (
        ("mistral4", ("mistral-small-4", "mistral4", "ref_mistral4")),
        ("inkling2", ("inkling2", "inkling-2")),
        ("nemotron_h", ("nemotron", "nemotron_h")),
        ("gemma4", ("gemma4", "gemma-4")),
        ("gpt_oss", ("gpt-oss", "gpt_oss", "gptoss")),
        ("qwen3_5", ("qwen3.5", "qwen3_5")),
        ("qwen3", ("qwen3", "qwen-3")),
        ("muse_spark", ("muse-spark", "muse_spark")),
        ("muse_glimmer", ("muse-glimmer", "muse_glimmer")),
        ("deepseek_v4", ("deepseek-v4", "deepseek_v4")),
        ("glm4", ("glm4", "glm-4")),
    )
    for fam, needles in checks:
        if any(nd in hay for nd in needles):
            return fam
    return "generic_llm"


def _detect_script_rel(config_rel: str, cfg_text: str) -> str:
    low_rel = config_rel.lower()
    low_txt = cfg_text.lower()
    if (
        "offline-grpo" in low_rel
        or "offline_grpo" in low_rel
        or "use_chunked_grpo_logprobs" in low_txt
        or "max_completion_length" in low_txt
    ):
        return "scripts/training/grpo/offline.py"
    return "scripts/training/sft.py"


def _render_config_template(
    cfg_tmpl: str,
    *,
    seq: int,
    batch: int,
    max_steps: int,
    data: str,
    out_dir: str,
    model_dir: str | None = None,
) -> str:
    mistral_dir = model_dir or os.environ.get("REF_MISTRAL4_BF16", "")
    ref_model_dir = model_dir or os.environ.get("REF_MODEL_DIR", "")
    rendered = (
        cfg_tmpl.replace("${REF_SEQ}", str(seq))
        .replace("${REF_BATCH}", str(batch))
        .replace("${REF_STEPS}", str(max_steps))
        .replace("${REF_DATA}", str(data))
        .replace("${REF_OUTPUT_DIR}", out_dir)
    )
    if mistral_dir:
        rendered = rendered.replace("${REF_MISTRAL4_BF16}", mistral_dir)
    if ref_model_dir:
        rendered = rendered.replace("${REF_MODEL_DIR}", ref_model_dir)
    return rendered


def _merge_intervals_us(intervals: list[tuple[float, float]]) -> float:
    if not intervals:
        return 0.0
    intervals.sort()
    total = 0.0
    cur_s, cur_e = intervals[0]
    for s, e in intervals[1:]:
        if s <= cur_e:
            if e > cur_e:
                cur_e = e
        else:
            total += max(0.0, cur_e - cur_s)
            cur_s, cur_e = s, e
    total += max(0.0, cur_e - cur_s)
    return total


def _summarize_profile(prof: Any, wall_ms: float, meta: dict[str, Any]) -> dict[str, Any]:
    from torch.autograd import DeviceType

    events = list(prof.events())
    gpu_by_key: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "us": 0.0})
    cpu_by_key: dict[str, dict[str, Any]] = defaultdict(lambda: {"count": 0, "self_us": 0.0, "total_us": 0.0})
    gpu_intervals: list[tuple[float, float]] = []

    cuda_launch_count = 0
    cuda_launch_cpu_us = 0.0
    cuda_graph_launch_count = 0
    cuda_graph_launch_cpu_us = 0.0
    cuda_sync_count = 0
    cuda_sync_cpu_us = 0.0
    memcpy_count = 0
    memcpy_gpu_us = 0.0
    memset_count = 0
    memset_gpu_us = 0.0
    total_gpu_kernels = 0
    aten_mm_count = 0
    aten_mm_cpu_us = 0.0
    aten_mm_gpu_us = 0.0

    for ev in events:
        name = str(ev.name)
        dev_type = getattr(ev, "device_type", None)
        if dev_type == DeviceType.CUDA:
            # Filter Kineto annotation range wrappers cleanly without double-counting real CUDA kernels
            if _is_wrapper_cuda_event(name):
                continue
            dur_us = float(getattr(ev, "self_device_time_total", 0.0) or getattr(ev, "device_time_total", 0.0) or 0.0)
            if dur_us <= 0.0 and getattr(ev, "time_range", None) is not None:
                dur_us = float(ev.time_range.elapsed_us())
            gpu_by_key[name]["count"] += 1
            gpu_by_key[name]["us"] += dur_us
            tr = getattr(ev, "time_range", None)
            if tr is not None and tr.end > tr.start:
                gpu_intervals.append((float(tr.start), float(tr.end)))
            nl = name.lower()
            if "memcpy" in nl:
                memcpy_count += 1
                memcpy_gpu_us += dur_us
            elif "memset" in nl:
                memset_count += 1
                memset_gpu_us += dur_us
            else:
                total_gpu_kernels += 1
        else:
            self_cpu = float(getattr(ev, "self_cpu_time_total", 0.0) or 0.0)
            tot_cpu = float(getattr(ev, "cpu_time_total", 0.0) or 0.0)
            cpu_by_key[name]["count"] += 1
            cpu_by_key[name]["self_us"] += self_cpu
            cpu_by_key[name]["total_us"] += tot_cpu
            if name in ("cudaLaunchKernel", "cudaLaunchKernelExC", "cuLaunchKernel", "cuLaunchKernelEx"):
                cuda_launch_count += 1
                cuda_launch_cpu_us += self_cpu
            elif name == "cudaGraphLaunch":
                cuda_graph_launch_count += 1
                cuda_graph_launch_cpu_us += self_cpu
            elif "Synchronize" in name and name.startswith("cuda"):
                cuda_sync_count += 1
                cuda_sync_cpu_us += self_cpu
            if name in ("aten::mm", "aten::addmm", "aten::bmm"):
                aten_mm_count += 1
                aten_mm_cpu_us += self_cpu
                aten_mm_gpu_us += float(getattr(ev, "device_time_total", 0.0) or 0.0)

    total_gpu_ms = sum(v["us"] for v in gpu_by_key.values()) / 1000.0
    merged_gpu_active_ms = _merge_intervals_us(gpu_intervals) / 1000.0
    gpu_busy_pct = round(min(100.0, (merged_gpu_active_ms / max(wall_ms, 1e-6)) * 100.0), 2)

    buckets_ms: dict[str, float] = defaultdict(float)
    other_kernels: list[dict[str, Any]] = []
    all_kernels: list[dict[str, Any]] = []

    for k, v in sorted(gpu_by_key.items(), key=lambda kv: kv[1]["us"], reverse=True):
        ms = v["us"] / 1000.0
        b = _classify_gpu_kernel(k)
        buckets_ms[b] += ms
        row = {
            "key": k,
            "bucket": b,
            "count": v["count"],
            "self_cuda_ms": round(ms, 4),
            "pct_gpu": round((ms / max(total_gpu_ms, 1e-6)) * 100.0, 2),
        }
        all_kernels.append(row)
        if b == "other":
            other_kernels.append(row)

    gpu_buckets_ms = {b: round(buckets_ms.get(b, 0.0), 3) for b in ORDERED_BUCKETS}
    gpu_buckets_pct = {
        b: round((buckets_ms.get(b, 0.0) / max(total_gpu_ms, 1e-6)) * 100.0, 2)
        for b in ORDERED_BUCKETS
    }

    top_20_cpu = [
        {
            "key": k,
            "count": v["count"],
            "self_cpu_ms": round(v["self_us"] / 1000.0, 3),
            "total_cpu_ms": round(v["total_us"] / 1000.0, 3),
            "pct_wall": round(((v["self_us"] / 1000.0) / max(wall_ms, 1e-6)) * 100.0, 2),
        }
        for k, v in sorted(cpu_by_key.items(), key=lambda kv: kv[1]["self_us"], reverse=True)[:20]
    ]

    total_cpu_tracked_ms = sum(v["self_us"] for v in cpu_by_key.values()) / 1000.0
    return {
        "stage": meta["stage"],
        "meta": meta,
        "step_wall_ms": round(wall_ms, 3),
        "total_gpu_kernel_ms": round(total_gpu_ms, 3),
        "merged_gpu_active_ms": round(merged_gpu_active_ms, 3),
        "gpu_busy_pct": gpu_busy_pct,
        "cpu_launch_stats": {
            "total_gpu_kernel_launches": total_gpu_kernels,
            "cuda_launch_api_calls": cuda_launch_count,
            "cuda_launch_api_self_cpu_ms": round(cuda_launch_cpu_us / 1000.0, 3),
            "cuda_launch_api_pct_wall": round(((cuda_launch_cpu_us / 1000.0) / max(wall_ms, 1e-6)) * 100.0, 2),
            "cuda_graph_launch_calls": cuda_graph_launch_count,
            "cuda_graph_launch_cpu_ms": round(cuda_graph_launch_cpu_us / 1000.0, 3),
            "cuda_sync_calls": cuda_sync_count,
            "cuda_sync_self_cpu_ms": round(cuda_sync_cpu_us / 1000.0, 3),
            "memcpy_count": memcpy_count,
            "memcpy_gpu_ms": round(memcpy_gpu_us / 1000.0, 3),
            "memset_count": memset_count,
            "memset_gpu_ms": round(memset_gpu_us / 1000.0, 3),
            "total_cpu_ops_self_ms": round(total_cpu_tracked_ms, 3),
            "untracked_python_overhead_ms": round(max(0.0, wall_ms - total_cpu_tracked_ms), 3),
        },
        "aten_mm_stats": {
            "count": aten_mm_count,
            "self_cpu_ms": round(aten_mm_cpu_us / 1000.0, 3),
            "total_cuda_ms": round(aten_mm_gpu_us / 1000.0, 3),
        },
        "gpu_buckets_ms": gpu_buckets_ms,
        "gpu_buckets_pct": gpu_buckets_pct,
        "top_35_gpu_kernels": all_kernels[:35],
        "top_15_other_kernels": other_kernels[:15],
        "top_20_cpu_ops": top_20_cpu,
    }


def _build_step_profiler_callback(profile_step: int, out_json: Path, meta: dict[str, Any], *, active_rank: bool):
    import torch
    from torch.profiler import ProfilerActivity, profile as torch_profile
    from transformers import TrainerCallback

    class StepProfilerCallback(TrainerCallback):
        def __init__(self) -> None:
            self.profile_step = profile_step
            self.out_json = out_json
            self.meta = meta
            self.active_rank = active_rank
            self._prof = None
            self._t0 = 0.0
            self._step_times_ms: list[float] = []
            self._step_t0 = 0.0

        def on_step_begin(self, args, state, control, **kwargs):
            if not self.active_rank:
                return
            torch.cuda.synchronize()
            self._step_t0 = time.perf_counter()
            if state.global_step == self.profile_step:
                self._t0 = time.perf_counter()
                self._prof = torch_profile(
                    activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA],
                    record_shapes=False,
                    with_stack=False,
                )
                self._prof.__enter__()

        def on_step_end(self, args, state, control, **kwargs):
            if not self.active_rank:
                return
            torch.cuda.synchronize()
            elapsed_ms = (time.perf_counter() - self._step_t0) * 1000.0
            if self._prof is not None:
                prof = self._prof
                self._prof = None
                prof.__exit__(None, None, None)
                wall_ms = (time.perf_counter() - self._t0) * 1000.0
                summary = _summarize_profile(
                    prof,
                    wall_ms,
                    {
                        **self.meta,
                        "unprofiled_step_times_ms": [round(x, 2) for x in self._step_times_ms],
                        "peak_allocated_gb": round(torch.cuda.max_memory_allocated() / (1024**3), 3),
                        "peak_reserved_gb": round(torch.cuda.max_memory_reserved() / (1024**3), 3),
                    },
                )
                self.out_json.parent.mkdir(parents=True, exist_ok=True)
                self.out_json.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
                print(f"PROFILE_WRITTEN {self.out_json}", flush=True)
            else:
                self._step_times_ms.append(elapsed_ms)

    return StepProfilerCallback()


def _attach_callback_to_trainer(script_rel: str, callback_factory) -> None:
    if "grpo/offline" in script_rel:
        import halo.trainers.grpo.offline.trainer as grpo_mod

        orig_init = grpo_mod.OfflineGRPOTrainer.__init__

        def patched_init(self, *pargs, **kwargs):
            cbs = list(kwargs.get("callbacks") or [])
            cbs.append(callback_factory())
            kwargs["callbacks"] = cbs
            return orig_init(self, *pargs, **kwargs)

        grpo_mod.OfflineGRPOTrainer.__init__ = patched_init
    else:
        import halo.trainers.sft as sft_mod

        orig_init = sft_mod.DistributedSFTTrainer.__init__

        def patched_init(self, *pargs, **kwargs):
            cbs = list(kwargs.get("callbacks") or [])
            cbs.append(callback_factory())
            kwargs["callbacks"] = cbs
            return orig_init(self, *pargs, **kwargs)

        sft_mod.DistributedSFTTrainer.__init__ = patched_init


def main() -> None:
    ap = argparse.ArgumentParser(description="Generic Architecture-Aware Halo SFT/GRPO Step Profiler")
    ap.add_argument("--wt", required=True, help="Halo worktree path")
    ap.add_argument(
        "--config-rel",
        default="scripts/benchmarks/reference/configs/inkling2-mini-sft-lora-1gpu.yaml",
        help="Target config path relative to --wt",
    )
    ap.add_argument("--data", required=True, help="Path to REF_DATA dataset dir/file")
    ap.add_argument("--seq", type=int, required=True)
    ap.add_argument("--batch", type=int, default=1)
    ap.add_argument("--warmup-steps", type=int, default=8)
    ap.add_argument("--out-json", required=True)
    ap.add_argument("--label", default="unknown")
    ap.add_argument("--model-family", default="", help="Optional model family override (auto-detected if omitted)")
    ap.add_argument(
        "--script-rel",
        "--trainer-script",
        dest="script_rel",
        default="",
        help="Optional Halo training script override (auto-detected if omitted)",
    )
    ap.add_argument("--model-dir", default="", help="Optional path for ${REF_MISTRAL4_BF16} / ${REF_MODEL_DIR}")
    args = ap.parse_args()

    import torch

    wt = Path(args.wt).resolve()
    os.chdir(wt)
    if str(wt) not in sys.path:
        sys.path.insert(0, str(wt))

    cfg_tmpl_path = wt / args.config_rel
    if not cfg_tmpl_path.exists():
        raise FileNotFoundError(f"Config template not found at {cfg_tmpl_path}")
    cfg_tmpl = cfg_tmpl_path.read_text(encoding="utf-8")

    model_family = args.model_family.strip() or _detect_model_family(args.config_rel, cfg_tmpl)
    script_rel = args.script_rel.strip() or _detect_script_rel(args.config_rel, cfg_tmpl)

    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))

    work_dir = Path(tempfile.mkdtemp(prefix=f"prof_{model_family}_r{rank}_s{args.seq}_b{args.batch}_"))
    out_dir = str(work_dir / "out")
    max_steps = args.warmup_steps + 2  # warmup steps 0..W-1, profile step W, 1 trailing unprofiled step W+1
    rendered = _render_config_template(
        cfg_tmpl,
        seq=args.seq,
        batch=args.batch,
        max_steps=max_steps,
        data=args.data,
        out_dir=out_dir,
        model_dir=args.model_dir or None,
    )
    cfg_path = work_dir / "profile_cfg.yaml"
    cfg_path.write_text(rendered, encoding="utf-8")

    gpu_name = torch.cuda.get_device_name(local_rank) if torch.cuda.is_available() else "cpu"
    meta = {
        "stage": f"{model_family} {args.label} 1-Step Profiler ({Path(args.config_rel).stem}, s{args.seq} b{args.batch})",
        "label": args.label,
        "model_family": model_family,
        "config_rel": args.config_rel,
        "script_rel": script_rel,
        "seq": args.seq,
        "batch": args.batch,
        "profile_step": args.warmup_steps,
        "rank": rank,
        "world_size": world_size,
        "ep_shared_overlap_env": os.environ.get("HALO_EP_SHARED_OVERLAP", "<default>"),
        "cuda_graphs_env": os.environ.get("HALO_INKLING_CUDA_GRAPHS", "<default>"),
        "torch": torch.__version__,
        "gpu": gpu_name,
    }

    _attach_callback_to_trainer(
        script_rel,
        lambda: _build_step_profiler_callback(args.warmup_steps, Path(args.out_json), meta, active_rank=(rank == 0)),
    )
    sys.argv = [script_rel, str(cfg_path)]
    runpy.run_path(str(wt / script_rel), run_name="__main__")


if __name__ == "__main__":
    main()
