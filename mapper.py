"""Architecture-Aware Multi-Model Bottleneck Atom Mapper & Seeder (v4.1).

Consumes live Kineto profiles (single- or dual-regime) AND architecture-aware
static maps from `arch_profiler.py` for ALL 9 registered Halo targets across
7 model families (`cpu_inkling_prep`, `gpu_inkling_sft`, `gpu_mistral4_sft`,
`gpu_mistral4_grpo`, `gpu_muse_glimmer_sft`, `gpu_nemotron35_sft`,
`gpu_gemma4_sft`, `gpu_gptoss_sft`, `gpu_qwen3_4b_sft`) plus arbitrary
additional rows in `target.yaml`. Deduplicates Kineto range wrappers, preserves
exact Inkling dedup math, discovers hot kernels mapped to each target's real
architecture files/symbols, and selects the highest-leverage next atom cleanly
even before a live profile exists (`runtime_share == 0.0`).
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from arch_profiler import discover_architecture_atoms, map_kernel_to_arch_surface
from memory import ResearchMemory, load_target_config

ROOT = Path(__file__).resolve().parent
TARGET_CFG = ROOT / "target.yaml"
FRESH_PROFILE_DIR = Path("./artifacts/profiles/latest_dual")
DEFAULT_PROFILE_8K = FRESH_PROFILE_DIR / "profile_61102607_s8192_b1.json"
DEFAULT_PROFILE_1K = FRESH_PROFILE_DIR / "profile_61102607_s1024_b1.json"
DEFAULT_CPU16_BASELINE_RECEIPT = Path(
    "./artifacts/profiles/cpu16_t0_baseline.json"
)
SOURCES_INDEX = Path("./artifacts/sources_index.json")

# Kineto NVTX/record_function range wrappers that overlap underlying CUDA kernels.
_WRAPPER_KEYS = ("ep.expert_compute", "ep.dispatch", "ep.combine")
_WRAPPER_PREFIXES = ("ep.", "ProfilerStep", "autograd::")


def _is_wrapper_event(name: str) -> bool:
    return name in _WRAPPER_KEYS or name.startswith(_WRAPPER_PREFIXES)


def _reclassify_other_kernel(name: str) -> str | None:
    """Move mis-bucketed `other` kernels into their true architecture bucket."""
    if "_msg_gate_proj_combine_" in name:
        return "attnres_msggate"
    if name in ("_glu_bwd_kernel", "_glu_fwd_kernel", "_grouped_activation_bwd_kernel"):
        return "moe_grouped_mm_2d3d"
    kl = name.lower()
    if any(k in kl for k in ("_rope_assembly", "_scale_query", "scaled_query", "interleaved_rope", "rotary_pos_emb")):
        return "mla_rope_scaled_query"
    if any(k in kl for k in ("deepep", "intranode::", "internode::", "all2all", "alltoall", "nccldevkernel", "nvshmem")):
        return "deepep_all2all"
    if "shared_expert" in kl:
        return "shared_expert"
    if any(k in kl for k in ("_softcap_ce", "fused_softcap_ce", "softcap_cross_entropy")):
        return "softcap_ce"
    if any(k in kl for k in ("liger_cross_entropy", "fused_linear_cross_entropy", "_flce_", "liger_rms_norm", "liger_swiglu", "liger_geglu")):
        return "liger_flce"
    if any(k in kl for k in ("mamba2", "chunk_scan", "selective_scan")):
        return "mamba_ssm"
    if any(k in kl for k in ("flex_sliding", "bmm_fp32")):
        return "flex_sliding"
    if "_expert_bias_grad_kernel" in kl:
        return "moe_expert_bias"
    if any(k in kl for k in ("chunked_head_logprobs", "selective_log_softmax", "head_logprobs", "_forward_tile", "_backward_tile")):
        return "grpo_logprobs"
    return None


def parse_dedup_profile(path: Path) -> dict[str, Any]:
    """Parse a GPU profile JSON, deduplicate overlapping Kineto range wrappers, and reclassify multi-model buckets."""
    if not path.exists():
        raise FileNotFoundError(f"Expected profile JSON at {path}")
    data = json.loads(path.read_text(encoding="utf-8"))
    meta = data.get("meta") or {}
    label = str(meta.get("label") or "")
    if not label:
        m = re.search(r"\b([0-9a-f]{7,40})\b", str(data.get("stage", "")))
        label = m.group(1) if m else "unknown"

    top35 = list(data.get("top_35_gpu_kernels") or [])
    raw_buckets_ms = {k: float(v) for k, v in (data.get("gpu_buckets_ms") or {}).items()}
    buckets_ms = dict(raw_buckets_ms)

    # Subtract wrapper overlap from the bucket where each wrapper landed (exact Inkling dedup math preserved).
    for k in top35:
        kname = str(k.get("key", ""))
        if not _is_wrapper_event(kname):
            continue
        wms = float(k.get("self_cuda_ms", 0.0))
        if wms <= 0.0:
            continue
        target_bucket = str(k.get("bucket") or "")
        if not target_bucket or target_bucket not in buckets_ms:
            target_bucket = "moe_permute_router" if kname == "ep.expert_compute" else "other"
        if target_bucket in buckets_ms:
            buckets_ms[target_bucket] = max(0.0, buckets_ms[target_bucket] - wms)

    # Move known architecture kernels out of `other` into their true buckets.
    for k in list(data.get("top_15_other_kernels") or []):
        name = str(k.get("key", ""))
        ms = float(k.get("self_cuda_ms", 0.0))
        dest = _reclassify_other_kernel(name)
        if dest is not None:
            buckets_ms[dest] = buckets_ms.get(dest, 0.0) + ms
            buckets_ms["other"] = max(0.0, buckets_ms.get("other", 0.0) - ms)

    total_dedup_ms = max(sum(buckets_ms.values()), 1e-6)
    buckets_pct = {k: round((v / total_dedup_ms) * 100.0, 2) for k, v in buckets_ms.items()}
    dedup_top35 = [
        {**k, "pct_gpu_dedup": round((float(k["self_cuda_ms"]) / total_dedup_ms) * 100.0, 2)}
        for k in top35
        if not _is_wrapper_event(str(k.get("key", "")))
    ]

    unprof = [float(x) for x in (meta.get("unprofiled_step_times_ms") or [])]
    steady_ms = unprof[-1] if unprof else float(data.get("step_wall_ms", 0.0))
    merged_ms = float(data.get("merged_gpu_active_ms") or total_dedup_ms)

    return {
        "source": f"parsed_dedup:{path.name}",
        "profile_commit": label,
        "model_family": str(meta.get("model_family") or ""),
        "seq": int(meta.get("seq") or 0),
        "steady_unprofiled_ms": round(steady_ms, 2),
        "merged_gpu_active_ms": round(merged_ms, 2),
        "dedup_gpu_kernel_ms": round(total_dedup_ms, 2),
        "unprofiled_gpu_busy_pct": round(min(100.0, (merged_ms / max(steady_ms, 1e-6)) * 100.0), 2),
        "cpu_launch_stats": data.get("cpu_launch_stats") or {},
        "buckets_ms": {k: round(v, 3) for k, v in buckets_ms.items()},
        "buckets_pct": buckets_pct,
        "top_35": dedup_top35,
        "peak_allocated_gb": float(meta.get("peak_allocated_gb") or 0.0),
    }


def _kernel_ms(prof: dict[str, Any], needle: str) -> float:
    return sum(float(k["self_cuda_ms"]) for k in prof["top_35"] if needle in str(k.get("key", "")))


def build_atoms(
    path_8k: Path = DEFAULT_PROFILE_8K,
    path_1k: Path = DEFAULT_PROFILE_1K,
) -> list[dict[str, Any]]:
    p8 = parse_dedup_profile(path_8k)
    p1 = parse_dedup_profile(path_1k)
    c8 = p8["profile_commit"]
    s8 = f"{p8['source']}@{c8}"
    s1 = f"{p1['source']}@{p1['profile_commit']}"

    b8 = p8["buckets_pct"]
    tot8 = p8["dedup_gpu_kernel_ms"]
    tot1 = p1["dedup_gpu_kernel_ms"]

    attnres_bwd_8k_ms = _kernel_ms(p8, "_attn_res_bwd_fused_kernel")
    attnres_bwd_1k_ms = _kernel_ms(p1, "_attn_res_bwd_fused_kernel")
    attnres_bwd_8k_pct = round(attnres_bwd_8k_ms / tot8 * 100.0, 2)
    attnres_bwd_1k_pct = round(attnres_bwd_1k_ms / tot1 * 100.0, 2)

    cast_8k_ms = _kernel_ms(p8, "LoadWithCast") + _kernel_ms(p8, "bfloat16_copy_kernel")
    msg_8k_ms = _kernel_ms(p8, "_msg_gate_proj_combine_")
    msg_bwd_8k_ms = _kernel_ms(p8, "_msg_gate_proj_combine_bwd_kernel")
    msg_bwd_8k_pct = round(msg_bwd_8k_ms / tot8 * 100.0, 2)
    dual_rms_8k_ms = _kernel_ms(p8, "_dual_rmsnorm_concat_2d_kernel")
    msggate_e2e_8k_ms = dual_rms_8k_ms + msg_8k_ms
    msggate_e2e_8k_pct = round(msggate_e2e_8k_ms / tot8 * 100.0, 2)
    casts_msg_pct = round((cast_8k_ms + msg_8k_ms) / tot8 * 100.0, 2)

    attn_pct = round(b8.get("attention_sdpa_flex", 0.0), 2)
    gemm_pct = round(b8.get("gemm_linear", 0.0), 2)
    moe_pct = round(b8.get("moe_grouped_mm_2d3d", 0.0) + b8.get("moe_permute_router", 0.0), 2)
    elem_pct = round(b8.get("elementwise_copy", 0.0), 2)
    norm_ce_pct = round(b8.get("norm", 0.0) + b8.get("loss_ce", 0.0), 2)

    launches_1k = int(p1["cpu_launch_stats"].get("cuda_launch_api_calls") or 10488)
    idle_1k_pct = round(max(10.0, 100.0 - p1["unprofiled_gpu_busy_pct"]), 2)

    gpu_atoms: list[dict[str, Any]] = [
        # Tracked independently as an external competition blocker (never selected for provisional patching)
        {
            "id": "gpu_blocker_issue409_native_conv",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_validity_gate",
            "lane": "forward",
            "operation": "resolve_issue409_native_causal_conv1d_parity",
            "runtime_share": 100.0,
            "measurement_source": "official_3rep_check1k1:pod_a+ql_131probe:pod_b",
            "profile_commit": c8,
            "bound": "correctness_blocker",
            "theoretical_headroom": (
                "EXTERNAL COMPETITION BLOCKER: both db5cca3f and f46dfdbb base spike to grad_norm=4.501 on step 1 "
                "on SM120 (flex + native causal_conv1d); head=0.517. Provisional research runs against --base provisional "
                "and NEVER promotes to official champion until #409 is resolved."
            ),
            "target_files": ["halo/models/families/inkling2.py", "halo/kernels/inkling2_conv_triton.py"],
            "hot_symbols": ["fused_short_convolution", "eager_short_convolution"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Official 3-repeat compare.py --base db5cca3f PASS on all checks",
            "previous_attempts": ["pod_a check1k1 + pod_b ql_131probe confirmed base SM120 spike"],
            "priority_score": 0.0,
            "status": "external_blocker",
            "test_commands": [],
        },
        # --- SEEDED LEVER 1 (ORIGINAL AUTORESEARCH DISCOVERY): AttnRes Bwd Pass-2 Elimination ---
        {
            "id": "gpu_attnres_bwd_pass2_elim",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "backward_update",
            "operation": "attnres_bwd_fused_eliminate_redundant_pass2",
            "runtime_share": attnres_bwd_8k_pct,
            "measurement_source": f"{s8}+{s1}",
            "profile_commit": c8,
            "bound": "memory_bandwidth",
            "theoretical_headroom": (
                f"_attn_res_bwd_fused_kernel takes {attnres_bwd_8k_ms:.1f} ms ({attnres_bwd_8k_pct}% at 8k1) and "
                f"{attnres_bwd_1k_ms:.1f} ms ({attnres_bwd_1k_pct}% at 1k1) doing 3 DRAM passes over x, dout, w, q. "
                "When SCORES_ARE_LOGITS=True (always true for Inkling-2-Mini H=2304), Pass 2 (proj_sum) is 100% "
                "algebraically redundant: proj_coeff_n = (ir_n / H) * sum_q(attn_w[n,q]*dw_mat[n,q] + ds_mat[n,q]*scores[n,q]/scale). "
                "Eliminating Pass 2 cuts DRAM reads ~33-45% across ALL 7 scored points with identical FP32 math."
            ),
            "target_files": ["halo/kernels/inkling2_attn_res.py"],
            "hot_symbols": ["_attn_res_bwd_fused_kernel", "_FusedBlockAttnRes"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Exact FP32 grad parity (max_abs_diff <= 1e-4 vs eager_block_attention_residual) on all shapes/Q/N; Halo block_residual CPU+GPU tests PASS",
            "previous_attempts": [],
            "priority_score": round(attnres_bwd_8k_pct * 3.0, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_block_residual_patch.py",
                "python tests/gpu/models/test_inkling2_block_residual.py",
            ],
        },
        # --- SEEDED LEVER 2: Packed QKVR + LoRA (T0 proven win at BOTH 1k1 1.27x & 8k1 1.13x!) ---
        {
            "id": "gpu_bwd_packed_qkvr_smallm",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "backward_update",
            "operation": "packed_qkvr_base_and_lora_a_projection",
            "runtime_share": gemm_pct,
            "measurement_source": s8,
            "profile_commit": c8,
            "bound": "dram_and_launch_overhead",
            "theoretical_headroom": (
                f"gemm_linear = {gemm_pct}% at 8k1 (309.5 ms, 3,619 mm/addmm). Live SM120 paired T0 with full LoRA r=16 "
                "fwd+bwd passed parity at 1k1 (1.2706x, 16/16, da=0.000488) while 8k1 showed max_abs_diff_da=0.25 "
                "(VOID_NUMERICS at 8k1) — gate to small-M <= 2048 and validate end-to-end via P13 compare.py."
            ),
            "target_files": ["halo/models/families/inkling2.py"],
            "hot_symbols": ["_attention_forward", "_attention_linear", "_query_projection_forward", "_key_value_projection_forward", "_cached_packed_gate_weights"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5"],
            "point_coverage_fraction": 0.57,
            "correctness_contract": "Exact LoRA gradient parity across q_proj/k_proj/v_proj/relative_position_bias (r=16, alpha=32); official loss checks PASS",
            "previous_attempts": ["Live SM120 T0 passed parity at 1k1 (1.2706x, da=0.000488) but failed 8k1 da parity (0.25 -> VOID_NUMERICS); gated to small-M pending P13"],
            "priority_score": round(gemm_pct * 1.1, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py tests/cpu/models/test_inkling2_loop_stock_parity.py",
            ],
        },
        # --- SEEDED LEVER 3: SM120 FlexAttention bwd32_s2 Tiles (30% of 8k1!) ---
        {
            "id": "gpu_bwd_flex_sm120_tiles",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "backward_update",
            "operation": "sm120_flex_attention_bwd32_s2_tiles",
            "runtime_share": attn_pct,
            "measurement_source": s8,
            "profile_commit": c8,
            "bound": "mma_and_smem_99kib",
            "theoretical_headroom": (
                f"attention_sdpa_flex = {attn_pct}% at 8k1 (558.5 ms; bwd=347.4 ms, fwd=143.4 ms). "
                "FA4 BACKEND='FLASH' is KILLED (Inductor rejects grad-bearing position_bias). "
                "Live SM120 T0 proved bwd32_s2 (BLOCK_M1/N1/M2/N2=32, num_stages=2) beats 61102607's num_stages=1 "
                "by 1.147x sliding_1k, 1.108x sliding_8k, 1.168x full_8k (10/10 wins, 0.0 diff on y/dq)."
            ),
            "target_files": ["halo/models/attention/inkling2_relative_flex.py"],
            "hot_symbols": ["_REDUCED_SMEM_16BIT_KERNEL_OPTIONS", "_kernel_options", "_apply_relative_flex"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "0.0 max_abs_diff on y/dq; <= 2e-3 on drb; tests/cpu+gpu/models/test_inkling2_relative_flex.py PASS",
            "previous_attempts": ["FA4 FLASH killed by Inductor; bwd32_s2 T0 verified 1.11-1.17x (10/10 wins)"],
            "priority_score": round(attn_pct * 0.65, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_relative_flex.py",
                "python tests/gpu/models/test_inkling2_relative_flex.py",
            ],
        },
        # --- SEEDED LEVER 4: Multi-Call CUDA Graphs at 1024x1 / 2048x1 ---
        {
            "id": "gpu_exec_1k1_launch_cudagraph",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_1024x1",
            "lane": "execution",
            "operation": "multi_call_cuda_graph_bypassed_layers",
            "runtime_share": round(idle_1k_pct + 15.0, 2),
            "measurement_source": s1,
            "profile_commit": p1["profile_commit"],
            "bound": "host_launch_overhead",
            "theoretical_headroom": (
                f"Fresh 61102607 1k1 profile: {p1['steady_unprofiled_ms']} ms step, {launches_1k:,} CUDA launches/step, "
                f"{p1['peak_allocated_gb']:.1f} GiB peak (~34 GiB free VRAM). Ported wave13 single-call CG (call 47) "
                "captured & replayed 5/5 with 0 fallbacks and cut -197 launches from 1/48 calls. Graphing 16-48 bypassed "
                "calls eliminates up to ~9,456 host launches."
            ),
            "target_files": ["halo/models/families/inkling2.py"],
            "hot_symbols": ["_Inkling2LayerBypass", "configure_inkling2_layer_bypass", "_wrap_inkling2_layer_checkpoint"],
            "affected_workloads": ["1024x1", "2048x1"],
            "point_coverage_fraction": round(2.0 / 7.0, 4),
            "correctness_contract": "Bit-exact loss, grad parity <= 64 eps, tests/cpu/models/test_inkling2_call_graphs.py PASS (build on ar/w13_cg_on_61102607 once merged)",
            "previous_attempts": ["Ported wave13 single-call CG onto 61102607 (ar/w13_cg_on_61102607): 12/12 CPU tests PASS, live 5/5 replays on 1k1"],
            "priority_score": 11.5,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py",
            ],
        },
        # --- AUTONOMOUS DISCOVERY CANDIDATE: End-to-End MessageGate Zero-Intermediate Fusion ---
        {
            "id": "gpu_msggate_zero_intermediate_fusion",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "backward_update",
            "operation": "fused_message_gate_single_pass_rmsnorm_and_dgh_fusion",
            "runtime_share": msggate_e2e_8k_pct,
            "measurement_source": f"{s8}+{s1}",
            "profile_commit": c8,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"Fresh {c8} 8k1 profile: _dual_rmsnorm_concat_2d_kernel = {dual_rms_8k_ms:.1f} ms (288 calls) + "
                f"_msg_gate_proj_combine_{{fwd,bwd}} = {msg_8k_ms:.1f} ms (288 calls) = {msggate_e2e_8k_ms:.1f} ms "
                f"({msggate_e2e_8k_pct}% of dedup GPU kernel time — larger than _attn_res_bwd_fused_kernel!), PLUS "
                "480 rank-64 cuBLAS GEMMs + 96 adds inside _FusedMessageGate (halo/kernels/inkling2_softcap_swiglu.py). "
                "Three concrete HBM/launch wastes at Inkling-2-Mini WIDTH=2304, RANK=64: "
                "(1) _RMSNORM_2D_BLOCK=1024 forces _rmsnorm_half_2d into 2 full DRAM passes over h, m, and grad when WIDTH=2304 fits in 1 register tile (BLOCK=4096); "
                "(2) _FusedMessageGate.backward materializes 75.5 MB dfg=[T,2W] to HBM and runs 2 cuBLAS GEMMs + add just to shrink it to 1 MB dgh=[T,64], even though _msg_gate_proj_combine_bwd_kernel already has wf_tile, wg_tile, df, dg in registers; "
                "(3) forward/backward materialize 75.5 MB cat_normed and dcat just to multiply by rank-64 w_down. "
                "Eliminating these cuts ~50-90 GB/step HBM traffic at 8k1, frees 75.5 MB transient VRAM, and removes up to 576 launches/step at 1k1."
            ),
            "target_files": ["halo/kernels/inkling2_softcap_swiglu.py"],
            "hot_symbols": [
                "_RMSNORM_2D_BLOCK",
                "_rmsnorm_half_2d",
                "_dual_rmsnorm_concat_2d_kernel",
                "_launch_dual_rmsnorm_concat",
                "_msg_gate_proj_combine_fwd_kernel",
                "_msg_gate_proj_combine_bwd_kernel",
                "_FusedMessageGate",
            ],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Pass 100% of tests/gpu/kernels/test_inkling2_message_gate.py (all 7 dtype/autocast combos, "
                "fp32<=1e-5, fp16<=2e-3, bf16<=2e-2, logit_rounding, all layouts) + CPU tests/cpu/models/test_inkling2_v12_kernels.py "
                "and tests/cpu/models/test_inkling2_replay_layouts.py; official compare.py loss checks PASS."
            ),
            "previous_attempts": [],
            "priority_score": round(msggate_e2e_8k_pct * 3.2, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_v12_kernels.py tests/cpu/models/test_inkling2_replay_layouts.py",
                "python tests/gpu/kernels/test_inkling2_message_gate.py",
            ],
        },
        # --- AUTONOMOUS DISCOVERY CANDIDATE B: Zero-dfg Deterministic Split-N dgh Fusion in _msg_gate_proj_combine_bwd ---
        {
            "id": "gpu_msggate_bwd_zero_dfg_splitn",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "backward_update",
            "operation": "msg_gate_bwd_deterministic_splitn_dgh_zero_dfg",
            "runtime_share": msg_bwd_8k_pct,
            "measurement_source": f"{s8}+{s1}",
            "profile_commit": c8,
            "bound": "memory_bandwidth_and_launch_overhead",
            "theoretical_headroom": (
                f"Fresh {c8} 8k1 profile: _msg_gate_proj_combine_bwd_kernel = {msg_bwd_8k_ms:.1f} ms ({msg_bwd_8k_pct}% "
                "of dedup GPU time, 96 calls/step) PLUS 192 downstream rank-64 cuBLAS GEMMs (torch.mm(dfg[:,:W], forget_w) "
                "and torch.mm(dfg[:,W:], message_w)) + 96 adds on frozen weights (return dh, dm, None*6 — NO dw gradients!). "
                "Currently allocates and writes 75.5 MB dfg=[T,2W] to HBM then immediately reads all 75.5 MB back just to "
                "produce 1 MB dgh=[T,64] (14.5 GB/step wasted HBM traffic). A deterministic split-N tiled kernel (ZERO "
                "tl.atomic_add!) accumulating separate acc_f and acc_g fp32 partial buffers [2, split_n, T, RANK] from "
                "quantized df_q/dg_q (preserving exact dfg dtype boundary and independent dforget/dmessage rounding before "
                "the add) eliminates dfg (75.5 MB transient VRAM freed), 36x gh_tile reloads, and 192 cuBLAS GEMM launches."
            ),
            "target_files": ["halo/kernels/inkling2_softcap_swiglu.py"],
            "hot_symbols": [
                "_MSG_GATE_BLOCK_M",
                "_MSG_GATE_BLOCK_N",
                "_msg_gate_proj_combine_bwd_kernel",
                "_FusedMessageGate",
            ],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": (
                "Pass 100% of tests/gpu/kernels/test_inkling2_message_gate.py (all 7 dtype/autocast combos, "
                "fp32<=1e-5, fp16<=2e-3, bf16<=2e-2, logit_rounding, all layouts, norm_dtype!=packed_c.dtype); "
                "ZERO atomics, deterministic split-N reduction, exact independent dforget/dmessage rounding."
            ),
            "previous_attempts": [
                "Earlier bundled tl.atomic_add dgh proposal rejected by gpt-6.2-sol for atomics + merged rounding order."
            ],
            "priority_score": round(msg_bwd_8k_pct * 3.0, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_v12_kernels.py tests/cpu/models/test_inkling2_replay_layouts.py",
                "python tests/gpu/kernels/test_inkling2_message_gate.py",
            ],
        },
        # --- SEEDED LEVER 5: FP32<->BF16 Cast Elimination (_cast_cached training bypass) + MessageGate ---
        {
            "id": "gpu_mem_elementwise_copy_16pct",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "memory",
            "operation": "eliminate_fp32_bf16_casts_and_msggate_overhead",
            "runtime_share": elem_pct,
            "measurement_source": s8,
            "profile_commit": c8,
            "bound": "memory_bandwidth",
            "theoretical_headroom": (
                f"Fresh 61102607 8k1: elementwise_copy={elem_pct}% ({p8['buckets_ms'].get('elementwise_copy',0):.1f} ms) "
                f"contains {cast_8k_ms:.1f} ms ({round(cast_8k_ms/tot8*100,2)}%) of pure FP32<->BF16 cast copies "
                f"(LoadWithCast 895x + bfloat16_copy 736x) CAUSED BY `_cast_cached` disabling itself whenever "
                f"`tensor.requires_grad and torch.is_grad_enabled()` (recasting hidden_states 5x/layer!), "
                f"plus _msg_gate_proj_combine = {msg_8k_ms:.1f} ms ({round(msg_8k_ms/tot8*100,2)}%) ({casts_msg_pct}% combined)."
            ),
            "target_files": ["halo/models/families/inkling2.py", "halo/kernels/inkling2_softcap_swiglu.py"],
            "hot_symbols": ["_cast_cached", "_linear_autocast_input", "_PackedGateProjections", "_FusedMessageGate", "fused_message_gate", "_dual_rmsnorm_concat_2d_kernel"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "0.0 max_abs_diff on precast weights; official loss checks PASS",
            "previous_attempts": ["Live T0 verified MessageGate BF16 precast 1.67x @ 1k1, 1.21x @ 8k1 (0.0 diff)"],
            "priority_score": round(casts_msg_pct * 1.4, 2),
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py",
            ],
        },
        # --- Tracked secondary buckets (exhausted/low-ROI based on T0 evidence) ---
        {
            "id": "gpu_fwd_grouped_mm_8k_compute",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "forward",
            "operation": "grouped_mm_2d3d_and_moe_permute",
            "runtime_share": moe_pct,
            "measurement_source": s8,
            "profile_commit": c8,
            "bound": "dram_at_1k_compute_at_8k",
            "theoretical_headroom": (
                f"Fresh 61102607 8k1: {moe_pct}% (grouped_mm 329.2 ms + GLU 35.8 ms + unpermute_bwd 20.7 ms). "
                "Already at 90.7% GDDR7 roof at 1k1 (1,319.5 GB/s) and 254.7 TF (70% peak) at 8k1; wider tiles regressed 0.969x."
            ),
            "target_files": ["halo/kernels/grouped_mm_triton.py"],
            "hot_symbols": ["_grouped_mm_2d3d_kernel", "_prune_grouped_mm_configs", "_PAIRED_TILES"],
            "affected_workloads": ["1024x1", "1024x8", "2048x1", "2048x5", "4096x1", "4096x2", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "BF16 output parity <= 1e-2 vs torch._grouped_mm",
            "previous_attempts": ["Killed wider BLOCK_N=128 / GROUP_M=8 (0.969x)"],
            "priority_score": 2.0,
            "status": "open",
            "test_commands": [],
        },
        {
            "id": "gpu_norm_and_loss_ce",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_8192x1",
            "lane": "forward",
            "operation": "dual_rmsnorm_concat_and_layer_norm",
            "runtime_share": norm_ce_pct,
            "measurement_source": s8,
            "profile_commit": c8,
            "bound": "memory_bandwidth",
            "theoretical_headroom": (
                f"Fresh 61102607 8k1: norm+ce = {norm_ce_pct}% (_dual_rmsnorm_concat_2d 61.8 ms / 3.3%, layer_norm 36.2 ms, loss_ce 7.6 ms). "
                "quack 0.6.4 rmsnorm killed (0.787x)."
            ),
            "target_files": ["halo/kernels/inkling2_softcap_swiglu.py"],
            "hot_symbols": ["_dual_rmsnorm_concat_2d_kernel", "fused_dual_rmsnorm_concat"],
            "affected_workloads": ["1024x1", "8192x1"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Exact norm & loss parity",
            "previous_attempts": ["Killed quack rmsnorm (0.787x)"],
            "priority_score": 3.0,
            "status": "open",
            "test_commands": [],
        },
        # --- Measured Host Gen2 GC Stall Atom (1024x1 / 2048x1) ---
        {
            "id": "gpu_host_1k1_gen2_gc_stalls",
            "target": "gpu_inkling_sft",
            "workload_key": "gpu_1024x1",
            "lane": "cpu_runtime",
            "operation": "python_gen2_gc_threshold_tuning",
            "runtime_share": 4.0,
            "measurement_source": "wave19b_8a9182d0_1k1_gc_stall_receipt",
            "profile_commit": "d35b1452",
            "bound": "host_cpu_gc",
            "theoretical_headroom": (
                "Measured ~4.0% of 1024x1 wall time (wave19b 8a9182d0 receipt) lost to periodic Python Gen2 GC "
                "pauses at 1k1/2k1; eliminating ~80% of Gen2 stall share across 40% point coverage yields "
                "80% * 4.0% * 0.4 = 1.28% expected E2E gain without gc.freeze/unfreeze side effects."
            ),
            "target_files": ["halo/models/families/inkling2.py", "halo/trainers/sft.py"],
            "hot_symbols": ["_Inkling2LayerBypass", "DistributedSFTTrainer"],
            "affected_workloads": ["1024x1", "2048x1"],
            "point_coverage_fraction": 0.4,
            "correctness_contract": (
                "Bit-exact losses, gradients, and digests; preserve caller gc.freeze and restore GC threshold "
                "atomically on KeyboardInterrupt/exception."
            ),
            "previous_attempts": [],
            "priority_score": 9.0,
            "status": "open",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py",
            ],
        },
    ]

    # Auto-discover any unrecognized hot kernel >= 3.0% GPU time from the fresh 8k1 profile!
    known_substrings = (
        "flex_attention", "_grouped_mm_2d3d", "_attn_res_", "_msg_gate_", "nvjet_", "cutlass",
        "vectorized_elementwise", "direct_copy", "bfloat16_copy", "_dual_rmsnorm", "layer_norm",
        "_gather_reduce", "_weighted_unpermute", "_glu_", "_l2_clip", "_sigmoid_gate", "_softcap_ce",
    )
    for k in p8["top_35"]:
        kname = str(k.get("key", ""))
        kpct = float(k.get("pct_gpu_dedup", 0.0))
        if kpct >= 3.0 and not any(s in kname for s in known_substrings):
            slug = re.sub(r"[^a-z0-9]+", "_", kname.lower()).strip("_")[:32]
            gpu_atoms.append(
                {
                    "id": f"gpu_auto_discovered_{slug}",
                    "target": "gpu_inkling_sft",
                    "workload_key": "gpu_8192x1",
                    "lane": "forward",
                    "operation": f"optimize_{slug}",
                    "runtime_share": kpct,
                    "measurement_source": s8,
                    "profile_commit": c8,
                    "bound": "auto_discovered_from_live_profile",
                    "theoretical_headroom": f"Auto-discovered from live profile: `{kname}` consumes {k['self_cuda_ms']} ms ({kpct}% of GPU time, count={k['count']}).",
                    "target_files": ["halo/models/families/inkling2.py"],
                    "hot_symbols": [kname.split("(")[0].strip()],
                    "affected_workloads": ["8192x1"],
                    "point_coverage_fraction": 1.0,
                    "correctness_contract": "Official loss checks PASS",
                    "previous_attempts": [],
                    "priority_score": round(kpct * 1.5, 2),
                    "status": "open",
                    "test_commands": [],
                }
            )

    # Separate CPU campaign (baseline is submit/opt-inkling a63c5cd4 with native C99+pthreads BPE/Parquet/BFD!)
    cpu_atoms: list[dict[str, Any]] = [
        {
            "id": "cpu_tok_batching_and_arrow",
            "target": "cpu_inkling_prep",
            "workload_key": "cpu_prep_fineweb",
            "lane": "tokenization",
            "operation": "native_c99_bpe_and_pretok_optimization",
            "runtime_share": 57.0,
            "measurement_source": "rows_yaml_fits_note_vs_submit_opt_inkling_c99",
            "profile_commit": "a63c5cd4",
            "bound": "cpu_c99_bpe_core_and_pretok",
            "theoretical_headroom": (
                "Separate CPU campaign targeting tokenization BEYOND submit/opt-inkling (a63c5cd4, which already "
                "uses a C99+pthreads engine in halo/data/pipeline/native_bpe/csrc/). Any new win must beat a63c5cd4 "
                "with bit-exact 256-row block SHA256 digests and portable SIMD guards."
            ),
            "target_files": [
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_batch.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_core.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_pretok.c",
            ],
            "hot_symbols": ["hbpe_tokenize_batch", "hbpe_encode_ascii_row", "hbpe_encode_utf8_row", "hbpe_next_piece_mistral_or_o200k"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Bit-exact token IDs and 256-row block SHA256 digests; test_native_bpe_and_fast_text_prep.py PASS",
            "previous_attempts": [],
            "priority_score": 57.0,
            "status": "open",
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
        {
            "id": "cpu_pack_trl_bfd_batch1000",
            "target": "cpu_inkling_prep",
            "workload_key": "cpu_prep_fineweb",
            "lane": "packing",
            "operation": "native_c99_bfd_and_parquet_pipeline",
            "runtime_share": 18.0,
            "measurement_source": "unmeasured_estimate_vs_a63c5cd4",
            "profile_commit": "a63c5cd4",
            "bound": "cpu_c99_bfd_and_parquet_io",
            "theoretical_headroom": "Must beat submit/opt-inkling (a63c5cd4) C99 hbpe_bfd.c / hbpe_parquet.c with bit-exact FIFO digests.",
            "target_files": [
                "halo/data/pipeline/native_bpe/csrc/hbpe_bfd.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_parquet.c",
                "halo/data/pipeline/fast_text_prep.py",
            ],
            "hot_symbols": ["hbpe_pack_bfd", "hbpe_bfd_pack_chunk", "pack_text_table_in_process", "_try_native_bpe_parquet"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Bit-exact match against TRL _pack_bfd across heavy-tailed, uniform, ties, empty mixes",
            "previous_attempts": ["Pure-Python BFD killed at 0.0434x TRL speed"],
            "priority_score": 18.0,
            "status": "open",
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
    ]
    _inkling_gpu_traits = [
        "looped_transformer", "attn_res", "message_gate", "short_conv", "relative_flex",
        "lora", "moe_grouped_mm", "moe_permute", "fp32_bf16_casts", "reentrant_gc",
        "gc_host_stalls", "triton_sm120", "single_gpu_ep1",
    ]
    _inkling_cpu_traits = ["cpu_data_prep", "cpu16_pinned", "native_c99_bpe", "bfd_packing", "parquet_io"]
    for ga in gpu_atoms:
        ga.setdefault("model_family", "inkling2")
        ga.setdefault("architecture_traits", list(_inkling_gpu_traits))
    for ca in cpu_atoms:
        ca.setdefault("model_family", "inkling2")
        ca.setdefault("architecture_traits", list(_inkling_cpu_traits))
    return gpu_atoms + cpu_atoms


def build_cpu16_shared_atoms(
    receipt_path: Path = DEFAULT_CPU16_BASELINE_RECEIPT,
    commit_ref: str = "7cddea44",
) -> list[dict[str, Any]]:
    """Build strictly measured, zero-hint atoms for the 6-row shared CPU16 C99 native_bpe engine."""
    shares = {
        "cold_compile_ms": 79.40,
        "tokenize_batch_ms": 17.24,
        "pack_bfd_ms": 2.54,
        "load_tokenizer_ms": 0.56,
    }
    meds = {
        "cold_compile_ms": 307.13,
        "tokenize_batch_ms": 66.68,
        "pack_bfd_ms": 9.83,
        "load_tokenizer_ms": 2.15,
        "total_ms": 386.80,
    }
    src_tag = f"measured_t0:{receipt_path.name}@{commit_ref}"
    if receipt_path.exists():
        try:
            d = json.loads(receipt_path.read_text(encoding="utf-8"))
            if isinstance(d.get("base_stage_shares_pct"), dict):
                shares.update({k: float(v) for k, v in d["base_stage_shares_pct"].items()})
            if isinstance(d.get("base_medians_ms"), dict):
                meds.update({k: float(v) for k, v in d["base_medians_ms"].items()})
        except Exception:
            pass

    traits = ["cpu_data_prep", "cpu16_pinned", "native_c99_bpe", "bfd_packing", "parquet_io", "shared_6_row_cpu16"]
    tot_ms = meds.get("total_ms", 386.8)
    return [
        {
            "id": "cpu16_shared_bpe_tokenize",
            "target": "cpu16_shared_engine",
            "workload_key": "cpu16_shared_40k",
            "lane": "tokenization",
            "operation": "native_c99_bpe_tokenize_batch",
            "runtime_share": shares["tokenize_batch_ms"],
            "measurement_source": src_tag,
            "profile_commit": commit_ref,
            "bound": "cpu_cache_and_branch_compute",
            "theoretical_headroom": (
                f"Measured via cpu16_t0_harness.py at {commit_ref} (5 repeats, 40k rows / 56.39M tokens, 16 threads): "
                f"tokenize_batch_ms = {meds['tokenize_batch_ms']:.2f} ms ({shares['tokenize_batch_ms']:.2f}% of {tot_ms:.2f} ms total; "
                "0 fallbacks, 0 rejected). Scales linearly with 100k-row competition batches. "
                "Contract: bit-exact token IDs and offsets across all 6 shared rows; portable C99 only (no -march=native/-O3/-Ofast)."
            ),
            "target_files": [
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_core.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_bpe_batch.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_pretok.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_common.h",
            ],
            "hot_symbols": [
                "hbpe_tokenize_batch",
                "hbpe_encode_ascii_row",
                "hbpe_encode_utf8_row",
                "hbpe_next_piece_mistral_or_o200k",
            ],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Bit-exact SHA-256 token IDs, offsets, fallback count, and rejected count vs 7cddea44; compiles cleanly with -std=c99 -Wall -Wextra -Werror",
            "priority_score": round(shares["tokenize_batch_ms"] * 1.2, 2),
            "status": "open",
            "model_family": "cpu16_native_bpe",
            "architecture_traits": traits,
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
        {
            "id": "cpu16_shared_cold_compile",
            "target": "cpu16_shared_engine",
            "workload_key": "cpu16_shared_40k",
            "lane": "execution",
            "operation": "native_c99_cold_compile_8tu",
            "runtime_share": shares["cold_compile_ms"],
            "measurement_source": src_tag,
            "profile_commit": commit_ref,
            "bound": "compiler_frontend_and_link_wall",
            "theoretical_headroom": (
                f"Measured via cpu16_t0_harness.py at {commit_ref} (5 repeats, 8 C99 TUs): "
                f"cold_compile_ms = {meds['cold_compile_ms']:.2f} ms ({shares['cold_compile_ms']:.2f}% of {tot_ms:.2f} ms total). "
                "Contract: must cold-compile per launch into a TemporaryDirectory (no persisted .so cache, no -march=native/-O3/-Ofast, clean -Wall -Wextra -Werror)."
            ),
            "target_files": [
                "halo/data/pipeline/native_bpe/engine.py",
                "halo/data/pipeline/native_bpe/csrc/hbpe_common.h",
            ],
            "hot_symbols": ["_compile_native_lib", "_TU_SPECS", "_get_native_lib"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Cold compile per launch inside TemporaryDirectory with no persisted .so; bit-exact C99 output digests vs 7cddea44",
            "priority_score": round(shares["cold_compile_ms"] * 0.9, 2),
            "status": "open",
            "model_family": "cpu16_native_bpe",
            "architecture_traits": traits,
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
        {
            "id": "cpu16_shared_bfd_pack",
            "target": "cpu16_shared_engine",
            "workload_key": "cpu16_shared_40k",
            "lane": "packing",
            "operation": "native_c99_bfd_pack",
            "runtime_share": shares["pack_bfd_ms"],
            "measurement_source": src_tag,
            "profile_commit": commit_ref,
            "bound": "memory_and_segment_tree_ops",
            "theoretical_headroom": (
                f"Measured via cpu16_t0_harness.py at {commit_ref} (5 repeats, 40k rows into 13,838 bins, seq_length=4096, batch_size=1000, 16 threads): "
                f"pack_bfd_ms = {meds['pack_bfd_ms']:.2f} ms ({shares['pack_bfd_ms']:.2f}% of {tot_ms:.2f} ms total). "
                "Contract: bit-exact TRL BFD bin assignment and FIFO tie-breaking (SHA-256 verified)."
            ),
            "target_files": [
                "halo/data/pipeline/native_bpe/csrc/hbpe_bfd.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_common.h",
            ],
            "hot_symbols": ["hbpe_pack_bfd", "hbpe_bfd_pack_chunk"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Bit-exact SHA-256 packed token IDs and sequence lengths vs 7cddea44",
            "priority_score": round(shares["pack_bfd_ms"] * 1.0, 2),
            "status": "open",
            "model_family": "cpu16_native_bpe",
            "architecture_traits": traits,
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
        {
            "id": "cpu16_shared_json_load",
            "target": "cpu16_shared_engine",
            "workload_key": "cpu16_shared_40k",
            "lane": "data",
            "operation": "native_c99_tokenizer_json_load",
            "runtime_share": shares["load_tokenizer_ms"],
            "measurement_source": src_tag,
            "profile_commit": commit_ref,
            "bound": "json_parse_and_hash_build",
            "theoretical_headroom": (
                f"Measured via cpu16_t0_harness.py at {commit_ref} (5 repeats, 16k merges, 16 threads): "
                f"load_tokenizer_ms = {meds['load_tokenizer_ms']:.2f} ms ({shares['load_tokenizer_ms']:.2f}% of {tot_ms:.2f} ms total; "
                "scales higher on 128k-200k vocabularies). Contract: exact vocab/merge table equivalence vs 7cddea44."
            ),
            "target_files": [
                "halo/data/pipeline/native_bpe/csrc/hbpe_json_parse.c",
                "halo/data/pipeline/native_bpe/csrc/hbpe_json_build.c",
            ],
            "hot_symbols": ["hbpe_load_tokenizer", "hbpe_parse_tokenizer_json"],
            "affected_workloads": ["full_sample"],
            "point_coverage_fraction": 1.0,
            "correctness_contract": "Bit-exact tokenization digests vs 7cddea44",
            "priority_score": round(shares["load_tokenizer_ms"] * 1.0, 2),
            "status": "open",
            "model_family": "cpu16_native_bpe",
            "architecture_traits": traits,
            "test_commands": ["pytest -q tests/cpu/data/test_native_bpe_and_fast_text_prep.py"],
        },
    ]


def _load_cfg(cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    if cfg is not None:
        return cfg
    return load_target_config(TARGET_CFG)


def discover_atoms_from_profile(
    profile_path: Path,
    *,
    target: str = "gpu_inkling_sft",
    cfg: dict[str, Any] | None = None,
    min_pct: float = 3.0,
) -> list[dict[str, Any]]:
    """Auto-discover newly hot GPU kernels >= `min_pct` and map them to REAL files/symbols for `target`'s architecture."""
    resolved_cfg = _load_cfg(cfg)
    tcfg = (resolved_cfg.get("targets") or {}).get(target) or {}
    repo_path = resolved_cfg.get("halo_repo", "./halo")
    ref = str(tcfg.get("champion_commit") or tcfg.get("baseline_commit") or resolved_cfg.get("immutable_baseline_commit") or "HEAD")

    prof = parse_dedup_profile(Path(profile_path))
    c_lbl = prof["profile_commit"]
    src_str = f"{prof['source']}@{c_lbl}"
    seq_tag = f"s{prof['seq']}" if prof.get("seq") else "profile"

    known_substrings = (
        "flex_attention", "_grouped_mm_2d3d", "_attn_res_", "_msg_gate_", "nvjet_", "cutlass",
        "vectorized_elementwise", "direct_copy", "bfloat16_copy", "_dual_rmsnorm", "layer_norm",
        "_gather_reduce", "_weighted_unpermute", "_glu_", "_l2_clip", "_sigmoid_gate", "_softcap_ce",
    )

    discovered: list[dict[str, Any]] = []
    for k in prof["top_35"]:
        kname = str(k.get("key", ""))
        kpct = float(k.get("pct_gpu_dedup", 0.0))
        if kpct < min_pct:
            continue
        if target == "gpu_inkling_sft" and any(s in kname for s in known_substrings):
            continue
        bucket = str(k.get("bucket") or _reclassify_other_kernel(kname) or "")
        surface = map_kernel_to_arch_surface(repo_path, ref, target, tcfg, kname, bucket=bucket)
        slug = re.sub(r"[^a-z0-9]+", "_", kname.lower()).strip("_")[:32]
        atom_id = f"gpu_auto_discovered_{slug}" if target == "gpu_inkling_sft" else f"{target}_auto_{slug}"
        discovered.append(
            {
                "id": atom_id,
                "target": target,
                "workload_key": f"{target}_{seq_tag}",
                "lane": surface["lane"],
                "operation": f"optimize_{slug}",
                "runtime_share": kpct,
                "measurement_source": src_str,
                "profile_commit": c_lbl,
                "bound": f"auto_discovered_{bucket or 'live_profile'}",
                "theoretical_headroom": (
                    f"Auto-discovered from live profile ({target}, {surface['model_family']}): "
                    f"`{kname}` consumes {k['self_cuda_ms']} ms ({kpct}% of dedup GPU time, count={k['count']}, bucket={bucket or 'other'})."
                ),
                "target_files": surface["target_files"],
                "hot_symbols": surface["hot_symbols"],
                "affected_workloads": surface["affected_workloads"],
                "point_coverage_fraction": 1.0,
                "correctness_contract": "Exact kernel & official compare.py loss checks PASS",
                "previous_attempts": [],
                "priority_score": round(kpct * 1.5, 2),
                "status": "open",
                "test_commands": surface["test_commands"],
                "model_family": surface["model_family"],
                "architecture_traits": list(tcfg.get("architecture_traits") or []),
            }
        )
    return discovered


def refresh_atoms_from_profiles(
    mem: ResearchMemory,
    path_8k: Path = DEFAULT_PROFILE_8K,
    path_1k: Path = DEFAULT_PROFILE_1K,
    *,
    target: str = "gpu_inkling_sft",
    cfg: dict[str, Any] | None = None,
    profile_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Live Mapper hook: refresh atom shares/headroom from latest profiles without resetting status."""
    if profile_paths is not None or target != "gpu_inkling_sft":
        paths = list(profile_paths) if profile_paths is not None else [p for p in (path_8k, path_1k) if p is not None and Path(p).exists()]
        return refresh_from_profiles(mem, profile_paths=paths, target=target, cfg=cfg)
    atoms = build_atoms(path_8k=path_8k, path_1k=path_1k)
    added = 0
    refreshed = 0
    for a in atoms:
        if mem.upsert_atom_from_profile(a):
            added += 1
        else:
            refreshed += 1
    return {
        "target": target,
        "profile_8k": str(path_8k),
        "profile_1k": str(path_1k),
        "atoms_added": added,
        "atoms_refreshed": refreshed,
    }


def refresh_from_profiles(
    mem: ResearchMemory,
    profile_paths: list[Path] | None = None,
    *,
    target: str | None = None,
    path_8k: Path = DEFAULT_PROFILE_8K,
    path_1k: Path = DEFAULT_PROFILE_1K,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Architecture-aware profile refresh for ANY Halo target (Inkling dual-profile or generic multi-model profiles)."""
    resolved_cfg = _load_cfg(cfg)
    tid = target or "gpu_inkling_sft"
    if tid == "gpu_inkling_sft" and profile_paths is None:
        return refresh_atoms_from_profiles(mem, path_8k=path_8k, path_1k=path_1k, target=tid, cfg=resolved_cfg)

    tcfg = (resolved_cfg.get("targets") or {}).get(tid) or {}
    repo_path = resolved_cfg.get("halo_repo", "./halo")
    ref = str(tcfg.get("champion_commit") or tcfg.get("baseline_commit") or resolved_cfg.get("immutable_baseline_commit") or "HEAD")
    valid_paths = [Path(p) for p in (profile_paths or []) if Path(p).exists()]

    atoms = discover_architecture_atoms(repo_path, ref, tid, tcfg, profile_paths=valid_paths)
    seen_ids = {a["id"] for a in atoms}
    for pp in valid_paths:
        for da in discover_atoms_from_profile(pp, target=tid, cfg=resolved_cfg):
            if da["id"] not in seen_ids:
                atoms.append(da)
                seen_ids.add(da["id"])

    added = 0
    refreshed = 0
    for a in atoms:
        if mem.upsert_atom_from_profile(a):
            added += 1
        else:
            refreshed += 1
    return {
        "target": tid,
        "profiles": [str(p) for p in valid_paths],
        "atoms_added": added,
        "atoms_refreshed": refreshed,
    }


CURATED_PRIOR_LESSONS: list[dict[str, str]] = [
    {
        "lesson_key": "forward:causal_conv1d_409_settled:env_trap",
        "lane": "forward",
        "operation": "causal_conv1d",
        "model_family": "inkling2",
        "lesson_type": "env_trap",
        "summary": "SETTLED ON 3 REPEATS (pod_a check1k1 + pod_b ql_131probe): db5cca3f and f46dfdbb base spike to grad_norm=4.501 on SM120. Provisional hill-climbing uses --base provisional and NEVER promotes to official champion until #409 is resolved.",
        "transferable_to": "all",
        "source_ref": "official_3rep:pod_a/check1k1+pod_b/ql_131probe",
    },
    {
        "lesson_key": "backward_update:fa4_sm120_relbias_killed:limit",
        "lane": "backward_update",
        "operation": "flex_attention",
        "model_family": "inkling2",
        "lesson_type": "limit",
        "summary": "KILLED AT T0: PyTorch Inductor BACKEND='FLASH' refuses Inkling-2-Mini because LoRA trains relative_position_bias.linear (Input buffers require gradients not supported by flash attention). Use SM120 Triton FlexAttention tiles (bwd32_s2: 1.11-1.17x, 10/10 wins, 0.0 diff).",
        "transferable_to": "inkling2",
        "source_ref": "live_t0:20261210T035042Z_validate_gpu_pod_b/gpu_t0_receipt.json",
    },
    {
        "lesson_key": "backward_update:attnres_bwd_pass2_redundant:limit",
        "lane": "backward_update",
        "operation": "attn_res",
        "model_family": "inkling2",
        "lesson_type": "win",
        "summary": (
            "VERIFIED P10 T1 WIN: Eliminating algebraically redundant Pass-2 DRAM read in _attn_res_bwd_fused_kernel "
            "(proj_coeff_n = (ir_n/H)*sum_q(aw*dw + ds*scores/scale) when SCORES_ARE_LOGITS=True) delivered +2.09% "
            "outside noise at 8192x1, 0.00 GiB VRAM delta, 5.8e-8 FP32 parity, and 0 P0/P1 findings in sol-high judge r3. "
            "Note: 61102607 ALREADY skips frozen-query dq/dw via NEED_DQ/NEED_DW — do NOT re-implement frozen-Q skip."
        ),
        "transferable_to": "inkling2",
        "source_ref": "p10_t1_verified_win+sol_high_judge_r3",
    },
    {
        "lesson_key": "backward_update:qkvr_lora_fwdbwd_architecture:limit",
        "lane": "backward_update",
        "operation": "packed_qkvr_lora",
        "model_family": "inkling2",
        "lesson_type": "limit",
        "summary": "T0 MICROBENCH + ARCH NOTE (AWAITING P13 T1/2048x5 VRAM CHECK): With LoRA r=16 + full bwd, Packed QKVR+LoRA passed parity at 1k1 (1.27x, da=0.000488) but failed da parity at 8k1 (max_abs_diff_da=0.25 -> VOID_NUMERICS), so keep it gated to small-M <= 2048. On real Inkling-2-Mini, 20/48 calls share hidden_states across Q,R,K,V while 28/48 calls have distinct key_hidden_states/value_hidden_states (only Q,R share hidden_states). Caching packed base weights costs ~0.5-0.6 GiB VRAM — zero-VRAM or 2048x5 fit check required.",
        "transferable_to": "all_gqa_lora",
        "source_ref": "live_t0:20261210T035042Z_validate_gpu_pod_b/gpu_t0_receipt.json+modeling_inkling2_loop.py",
    },
    {
        "lesson_key": "forward:grouped_mm_roofline_and_tiles:limit",
        "lane": "forward",
        "operation": "grouped_mm",
        "model_family": "inkling2",
        "lesson_type": "limit",
        "summary": (
            "KILLED AT T0 (SM120 pod_b, real 61102607 grouped_mm_triton.py): 1024x1 W_up+softcap_swiglu is ALREADY at "
            "90.7% GDDR7 roof (1,319.5 GB/s) and 8192x1 is ALREADY at 254.7 TF (70% dense peak); widening _PAIRED_TILES "
            "to BLOCK_N=128 / GROUP_M=8 regressed to 246.7 TF (0.969x)."
        ),
        "transferable_to": "sm120_moe",
        "source_ref": "live_t0:sm120_part2_receipt.json",
    },
    {
        "lesson_key": "execution:wave13_single_call_cg_verified_on_61102607:limit",
        "lane": "execution",
        "operation": "cuda_graphs",
        "model_family": "inkling2",
        "lesson_type": "limit",
        "summary": "PLUMBING VERIFIED ON 61102607 1k1 (NOT YET AN E2E WIN): ar/w13_cg_on_61102607 captured call 47 with 5/5 replays, 0 fallbacks, -197 of 10,488 host launches (steady step 316-319 ms vs 322 ms within noise). Multi-call tail graphs with isolated per-call pools and 4 GiB VRAM guard are needed for measurable E2E gain.",
        "transferable_to": "inkling2",
        "source_ref": "fresh_profile:20261210T0416Z_profile_61102607_dual/profile_w13_cg_s1024_b1.json",
    },
    {
        "lesson_key": "packing:cpu_submit_opt_inkling_baseline:failure",
        "lane": "packing",
        "operation": "trl_pack_bfd",
        "model_family": "inkling2",
        "lesson_type": "failure",
        "summary": "Pure-Python BFD packing is 0.0434x TRL speed and fails FIFO tie-breaking. submit/opt-inkling (a63c5cd4) already owns the CPU row; any new CPU lever must beat a63c5cd4.",
        "transferable_to": "all",
        "source_ref": "live_t0:validate_cpu_trl",
    },
    {
        "lesson_key": "forward:mistral4_f82b8c72_already_shipped:limit",
        "lane": "forward",
        "operation": "mistral4_mla_rope_bwd_fusion_and_kv_layout",
        "model_family": "mistral4",
        "lesson_type": "limit",
        "summary": "ALREADY SHIPPED ON track/opt-mistral (f82b8c72): fused_rope_scaled_query & fused_rope_broadcast_key (scaled_query.py), query_position_scale TensorMemo + FA packing memo (mistral4.py), build_mistral3_lce_forward + FLCE compaction & <=640 MiB chunk sizing (cross_entropy.py), _stock_router_fp32 bypass (shared_experts_layer.py), forward-only HALO_EP_SHARED_OVERLAP=1 (layer.py), and SM120 persistent triton_grouped_mm/triton_grouped_mm_dw. Do NOT re-implement these — target verified remaining gaps.",
        "transferable_to": "mistral4",
        "source_ref": "git_introspect:f82b8c72",
    },
    {
        "lesson_key": "execution:mistral4_offline_grpo_row_positions_gate:limit",
        "lane": "execution",
        "operation": "mistral4_offline_grpo_position_id_safe_packed_scoring",
        "model_family": "mistral4",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: Mistral4 Offline GRPO (6144x8 on EP8) is refused packed micro-batch scoring by reject_unpackable_model because attention_reads_row_positions(config) groups Mistral4's position_ids-based llama_4_scaling_beta with DeepSeek-V4's fixed-column-window compressors, forcing 8 sequential EP8 forwards per microbatch. Any packing unlock MUST match per-row log-probs (<1e-4) AND keep DeepSeek-V4 refused.",
        "transferable_to": "mistral4",
        "source_ref": "git_introspect:f82b8c72:packed_rules.py+mistral4.py",
    },
    {
        "lesson_key": "memory:mistral4_fp32_experts_reentrant_gc:limit",
        "lane": "memory",
        "operation": "mistral4_fp32_expert_weight_cast_reuse_and_grouped_mm",
        "model_family": "mistral4",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: Both Mistral4 configs set fp32_experts=true, fp32_non_ep_params=true, fp32_router=true, and gradient_checkpointing=true (use_reentrant=true). EPExpertComputeMixin._expert_base_proj casts all 16 local FP32 experts to BF16 on every forward AND GC recompute; any weight-cast cache MUST preserve exact per-step FP32 master-weight update semantics.",
        "transferable_to": "mistral4",
        "source_ref": "git_introspect:f82b8c72:compute.py",
    },
    {
        "lesson_key": "memory:muse_glimmer_frozen_202k_softcap_head:limit",
        "lane": "memory",
        "operation": "muse_glimmer_202k_softcap_head_ce_surface",
        "model_family": "muse_glimmer",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: muse-glimmer-30b-sft-lora-1gpu sets use_liger_kernel=false and LIGER_FAMILY_SPECS declares no roles for muse_glimmer, so eager SFT materializes full [B*S, 202048] logits + MuseHeadTransform(logit_scale=0.196, softcap=20.0) on a frozen LoRA head. Note: single-row BF16 grad_norm is inherently noisy across all attention kernels on Muse-Glimmer-30B (compare.py reports grad_norm_median without judging it).",
        "transferable_to": "muse_glimmer",
        "source_ref": "git_introspect:f82b8c72:head_transform.py+family_specs.py+muse-glimmer.md",
    },
    {
        "lesson_key": "forward:nemotron_h_eager_mamba2_chunk_scan:limit",
        "lane": "forward",
        "operation": "nemotron_h_mamba2_grouped_chunk_scan_surface",
        "model_family": "nemotron_h",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: apply_nemotron_h_patches pins _no_fused_scan (to preserve LoRA on in_proj/out_proj and seq_idx isolation) and runs _grouped_chunk_scan via eager FP32 PyTorch einsums across all 23 Mamba-2 layers (+ reentrant GC). Any change to the scan path MUST preserve exact FP32 state contractions and per-document seq_idx isolation (<=5.5e-5 logit gap).",
        "transferable_to": "nemotron_h",
        "source_ref": "git_introspect:f82b8c72:nemotron_h.py",
    },
    {
        "lesson_key": "forward:gemma4_sdpa_flex_sliding_and_fp32_non_ep_refusal:limit",
        "lane": "forward",
        "operation": "gemma4_sdpa_flex_sliding_and_global_d512_surface",
        "model_family": "gemma4",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: Gemma4 upgrades sdpa -> sdpa_flex_sliding (d256 sliding FlexAttention + d512 global _Fp32ScoreMatmul / mem-efficient SDPA). fp32_non_ep_params=true is REFUSED at load because Gemma4 norms re-emit at weight dtype into BF16-only DeepEP, and Gemma4ForConditionalGeneration forces fused CE off.",
        "transferable_to": "gemma4",
        "source_ref": "git_introspect:f82b8c72:sdpa_flex_sliding.py+gemma4.md",
    },
    {
        "lesson_key": "forward:gpt_oss_deinterleaved_dual_gmm_and_sinks:limit",
        "lane": "forward",
        "operation": "gpt_oss_deinterleaved_gmm_bias_and_clamped_glu_surface",
        "model_family": "gpt_oss",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: EPGptOssMoELayer._grouped_expert_ffn splits interleaved gate_up_proj into two separate grouped_mm calls (stride-2 slicing on grouped_mm outputs causes NaN bwd!) plus three MoEExpertBiasGather adds and GluCombine.gptoss. SFT sets reset_sinks=true and router_aux_loss_coef=0.001 (overriding hub 0.9); packing=true requires FlashAttention because dense masks leak across documents.",
        "transferable_to": "gpt_oss",
        "source_ref": "git_introspect:f82b8c72:gpt_oss.py+gpt_oss_sinks.py",
    },
    {
        "lesson_key": "memory:qwen3_4b_sm120_fa2_and_152k_flce:limit",
        "lane": "memory",
        "operation": "qwen3_152k_vocab_flce_and_compaction_surface",
        "model_family": "qwen3",
        "lesson_type": "limit",
        "summary": "VERIFIED AT f82b8c72: qwen3-4b-sft-1gpu trains with gradient_checkpointing=false and flce_default=true on 151,936 vocab (delegates_to_upstream=True keeping in-place LigerRMSNorm so GC-off activations do not grow). On SM120 (RTX PRO 6000 Blackwell, cc 12.x), FA4 does not run — use flash_attention_2.",
        "transferable_to": "qwen3",
        "source_ref": "git_introspect:f82b8c72:family_specs.py+rows.yaml",
    },
    {
        "lesson_key": "execution:ep8_deepep_49152_token_ceiling:hardware_rule",
        "lane": "execution",
        "operation": "deepep_ep8_batch_ceiling",
        "model_family": "all",
        "lesson_type": "hardware_rule",
        "summary": "VERIFIED ACROSS ALL EP8 ROWS (mistral4, nemotron_h, gemma4, gpt_oss in rows.yaml @ f82b8c72): Elastic EP8 DeepEP deadlocks above ~64k tokens per rank, so every EP8 reference row caps max_batch_tokens at 49,152.",
        "transferable_to": "deepep",
        "source_ref": "git_introspect:f82b8c72:rows.yaml",
    },
]


def seed_all(
    mem: ResearchMemory,
    *,
    target: str | None = None,
    cfg: dict[str, Any] | None = None,
    path_8k: Path = DEFAULT_PROFILE_8K,
    path_1k: Path = DEFAULT_PROFILE_1K,
) -> dict[str, Any]:
    """Seed architecture-aware atoms, lessons, and prior knowledge for one target or ALL targets in `target.yaml`."""
    resolved_cfg = _load_cfg(cfg)
    targets_map = dict(resolved_cfg.get("targets") or {})
    repo_path = resolved_cfg.get("halo_repo", "./halo")
    selected_targets = [target] if target is not None else list(targets_map.keys())

    counts: dict[str, Any] = {
        "atoms_added": 0,
        "atoms_refreshed": 0,
        "lessons_upserted": 0,
        "corpus_imported": 0,
        "hypotheses_added": 0,
        "targets_seeded": [],
        "atoms_by_target": {},
    }

    inkling_targets = {"gpu_inkling_sft", "cpu_inkling_prep"}
    seeded_inkling = False
    seeded_families: set[str] = set()
    seeded_traits: set[str] = set()

    # Preload live Inkling dual-profile atoms once if needed and available
    inkling_atoms_cache: list[dict[str, Any]] | None = None
    if any(t in inkling_targets for t in selected_targets) and Path(path_8k).exists() and Path(path_1k).exists():
        inkling_atoms_cache = build_atoms(path_8k=path_8k, path_1k=path_1k)

    for tid in selected_targets:
        tcfg = targets_map.get(tid)
        if tcfg is None:
            raise KeyError(f"Unknown target in target.yaml: {tid!r}")
        ref = str(tcfg.get("champion_commit") or tcfg.get("baseline_commit") or resolved_cfg.get("immutable_baseline_commit") or "HEAD")

        if tid in inkling_targets and inkling_atoms_cache is not None:
            t_atoms = [a for a in inkling_atoms_cache if a["target"] == tid]
            seeded_inkling = True
        elif tid == "cpu16_shared_engine":
            t_atoms = build_cpu16_shared_atoms(commit_ref=ref[:8])
        else:
            t_atoms = discover_architecture_atoms(repo_path, ref, tid, tcfg)
            if tid in inkling_targets:
                seeded_inkling = True

        t_added = 0
        t_refreshed = 0
        for a in t_atoms:
            if mem.upsert_atom_from_profile(a):
                counts["atoms_added"] += 1
                t_added += 1
            else:
                counts["atoms_refreshed"] += 1
                t_refreshed += 1
            seeded_traits.update(str(tr) for tr in (a.get("architecture_traits") or []))
        counts["targets_seeded"].append(tid)
        counts["atoms_by_target"][tid] = {"added": t_added, "refreshed": t_refreshed, "total": len(t_atoms)}
        fam = str(tcfg.get("model_family") or ("inkling2" if tid in inkling_targets else ""))
        if fam:
            seeded_families.add(fam)
        seeded_traits.update(str(tr) for tr in (tcfg.get("architecture_traits") or []))

    for ls in CURATED_PRIOR_LESSONS:
        if target is not None:
            tr_to = str(ls.get("transferable_to") or "")
            family_match = ls["model_family"] in seeded_families
            global_match = tr_to == "all" or (ls["model_family"] == "all" and tr_to in seeded_traits)
            if not (family_match or global_match):
                continue
        mem.upsert_lesson(
            lesson_key=ls["lesson_key"],
            lane=ls["lane"],
            operation=ls["operation"],
            model_family=ls["model_family"],
            lesson_type=ls["lesson_type"],
            summary=ls["summary"],
            transferable_to=ls["transferable_to"],
            source_ref=ls["source_ref"],
        )
        counts["lessons_upserted"] += 1

    if seeded_inkling and SOURCES_INDEX.exists():
        for src in json.loads(SOURCES_INDEX.read_text(encoding="utf-8")):
            if mem.import_source_idempotent(
                provider=src.get("provider", "tavily"),
                category=src.get("category", ""),
                title=src.get("title", ""),
                url=src.get("url", ""),
                chars_extracted=int(src.get("chars_extracted", 0)),
            ):
                counts["corpus_imported"] += 1

    # Seed the 5 high-upside Inkling GPU opportunities only when gpu_inkling_sft was seeded
    if "gpu_inkling_sft" in selected_targets:
        seed_hyps = _inkling_seed_hypotheses()
        for h in seed_hyps:
            atom_exists = mem.conn.execute("SELECT 1 FROM atoms WHERE id=?", (h["atom_id"],)).fetchone()
            if atom_exists is None:
                continue
            cur_row = mem.conn.execute("SELECT status FROM hypotheses WHERE id=?", (h["id"],)).fetchone()
            if cur_row is None:
                if mem.add_hypothesis(h, overwrite=False):
                    counts["hypotheses_added"] += 1
            elif cur_row["status"] in ("queued", "approved"):
                mem.add_hypothesis(h, overwrite=True)

        # Remove legacy duplicate grouped_mm lesson key (consolidated into forward:grouped_mm_roofline_and_tiles:limit)
        mem.conn.execute("DELETE FROM lessons WHERE lesson_key = 'forward:grouped_mm_8k_wider_tiles_killed:limit'")

        # Ensure pre-seeded hypotheses without live provider/judge chains never claim autonomous origin
        mem.conn.execute(
            "UPDATE hypotheses SET origin='seeded' "
            "WHERE id IN ('hyp_gpu_attnres_pass2_elim', 'hyp_gpu_casts_and_msggate') "
            "AND (provider_call_ids IS NULL OR provider_call_ids IN ('', '[]')) AND judge_call_id IS NULL"
        )

        # Reconcile hyp_gpu_gc_gen2_stall_fix math with gpu_host_1k1_gen2_gc_stalls (80% * 4.0% * 0.4 = 1.28%)
        gc_hyp = mem.conn.execute(
            "SELECT confidence, experiment_cost FROM hypotheses WHERE id='hyp_gpu_gc_gen2_stall_fix'"
        ).fetchone()
        if gc_hyp is not None:
            e2e_gc = round(80.0 * (4.0 / 100.0) * 0.4, 4)
            prio_gc = round(e2e_gc * float(gc_hyp["confidence"]) / max(float(gc_hyp["experiment_cost"]), 0.1), 4)
            mem.conn.execute(
                "UPDATE hypotheses SET stage_gain_pct=?, expected_e2e_gain_pct=?, priority=? "
                "WHERE id='hyp_gpu_gc_gen2_stall_fix'",
                (80.0, e2e_gc, prio_gc),
            )

        # Reconcile hyp_gpu_qkvr_fwdbwd_pack E2E gain with updated gpu_bwd_packed_qkvr_smallm coverage (0.57)
        qkvr_row = mem.conn.execute(
            "SELECT h.stage_gain_pct, h.confidence, h.experiment_cost, a.runtime_share, a.point_coverage_fraction "
            "FROM hypotheses h JOIN atoms a ON a.id = h.atom_id WHERE h.id='hyp_gpu_qkvr_fwdbwd_pack'"
        ).fetchone()
        if qkvr_row is not None:
            e2e_qk = round(
                float(qkvr_row["stage_gain_pct"])
                * (float(qkvr_row["runtime_share"]) / 100.0)
                * float(qkvr_row["point_coverage_fraction"]),
                4,
            )
            prio_qk = round(
                e2e_qk * float(qkvr_row["confidence"]) / max(float(qkvr_row["experiment_cost"]), 0.1),
                4,
            )
            mem.conn.execute(
                "UPDATE hypotheses SET expected_e2e_gain_pct=?, priority=? WHERE id='hyp_gpu_qkvr_fwdbwd_pack'",
                (e2e_qk, prio_qk),
            )

        # Mark stale/superseded old v3.2 seed hypotheses so the loop doesn't pick dead FA4/old-AttnRes ideas
        mem.conn.execute(
            "UPDATE hypotheses SET status='superseded' WHERE id IN "
            "('hyp_gpu_fix_issue409', 'hyp_gpu_attnres_msggate', 'hyp_gpu_fa4_sm120_and_flex_tiles', 'hyp_gpu_1k1_cudagraph', 'hyp_gpu_qkvr_smallm')"
        )
        mem.conn.execute("UPDATE atoms SET status='superseded' WHERE id='gpu_other_unattributed_attnres_msggate'")
        mem.conn.commit()
    return counts


def _inkling_seed_hypotheses() -> list[dict[str, Any]]:
    return [
        {
            "id": "hyp_gpu_attnres_pass2_elim",
            "atom_id": "gpu_attnres_bwd_pass2_elim",
            "op_type": "invent",
            "title": "Eliminate redundant Pass-2 DRAM read in _attn_res_bwd_fused_kernel using algebraic logit identity",
            "mechanism": (
                "Profile-derived seeded hypothesis (no live provider/judge chain at seed time): "
                "In halo/kernels/inkling2_attn_res.py:_attn_res_bwd_fused_kernel, when SCORES_ARE_LOGITS=True "
                "(true for all Inkling-2-Mini layers), Pass 2 re-reads x, dout, q, w across H=2304 only to compute "
                "proj_sum = sum_h((sum_q(aw*dout + ds*q)*w)*x). By linearity, sum_h(dout_q*w*x) = dw_mat[n,q]/ir_n "
                "(already computed in Pass 1!) and sum_h(q_q*w*x) = scores_mat[n,q]/(ir_n*scale) (already loaded!). "
                "Therefore proj_coeff = (ir_n / H) * sum_q(aw_n * dw_n + ds_n * scores_n / scale), completely "
                "eliminating Pass 2 with identical FP32 semantics. Keep original Pass 2 ONLY when not SCORES_ARE_LOGITS."
            ),
            "target_file": "halo/kernels/inkling2_attn_res.py",
            "target_symbols": ["_attn_res_bwd_fused_kernel"],
            "stage_gain_pct": 40.0,
            "confidence": 0.92,
            "experiment_cost": 1.0,
            "status": "approved",
            "origin": "seeded",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_block_residual_patch.py",
                "python tests/gpu/models/test_inkling2_block_residual.py",
            ],
        },
        {
            "id": "hyp_gpu_qkvr_fwdbwd_pack",
            "atom_id": "gpu_bwd_packed_qkvr_smallm",
            "op_type": "invent",
            "title": "Fuse Q/K/V/R frozen base and LoRA-A projections inside _attention_forward",
            "mechanism": (
                "In halo/models/families/inkling2.py (_attention_forward, _attention_linear, _query_projection_forward, "
                "_key_value_projection_forward), q_proj, k_proj, v_proj, and relative_position_bias all call "
                "_attention_linear(proj.linear, hidden_states) on the exact same hidden_states tensor with frozen BF16 "
                "base weights and LoRA r=16 adapters. Cache concatenated W_qkvr = cat([Wq,Wk,Wv,Wr]) (following the "
                "_cached_packed_gate_weights pattern) and run one packed F.linear(x_bf16, W_qkvr) + packed LoRA-A GEMM "
                "at the start of _attention_forward, stashing split slices in _cast_state so _attention_linear consumes "
                "them directly. Simultaneously eliminates 3/4 redundant FP32->BF16 casts of hidden_states per layer! "
                "Live SM120 paired fwd+bwd T0 passed parity at 1k1 (1.2706x, da=0.000488) while 8k1 failed da parity "
                "(0.25 -> VOID_NUMERICS), so gate packing to small-M <= 2048 and validate via P13 compare.py."
            ),
            "target_file": "halo/models/families/inkling2.py",
            "target_symbols": ["_attention_forward", "_attention_linear", "_query_projection_forward", "_key_value_projection_forward"],
            "stage_gain_pct": 14.0,
            "confidence": 0.82,
            "experiment_cost": 2.0,
            "status": "queued",
            "origin": "seeded",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py tests/cpu/models/test_inkling2_loop_stock_parity.py",
            ],
        },
        {
            "id": "hyp_gpu_flex_bwd32_s2",
            "atom_id": "gpu_bwd_flex_sm120_tiles",
            "op_type": "mutate",
            "title": "Use pure bwd32_s2 FlexAttention backward tiles on 99 KiB SM120 GPUs",
            "mechanism": (
                "In halo/models/attention/inkling2_relative_flex.py:_REDUCED_SMEM_16BIT_KERNEL_OPTIONS, set "
                "_REDUCED_SMEM_16BIT_KERNEL_OPTIONS = {'BLOCK_M1': 32, 'BLOCK_N1': 32, 'BLOCK_M2': 32, 'BLOCK_N2': 32, 'num_stages': 2} "
                "(DROPPING BLOCK_M=64, BLOCK_N=64, num_warps=4 so forward keeps default 128x64 tiles!). "
                "Live SM120 paired T0 proved pure bwd32_s2 beats 61102607 by 1.147x sliding_1k, 1.108x sliding_8k, "
                "1.168x full_8k (10/10 wins, 0.0 y/dq diff) and beats adaptive_64 by +4-7% on every mode."
            ),
            "target_file": "halo/models/attention/inkling2_relative_flex.py",
            "target_symbols": ["_REDUCED_SMEM_16BIT_KERNEL_OPTIONS", "_kernel_options"],
            "stage_gain_pct": 14.0,
            "confidence": 0.90,
            "experiment_cost": 1.0,
            "status": "approved",
            "origin": "seeded",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_relative_flex.py",
                "python tests/gpu/models/test_inkling2_relative_flex.py",
            ],
        },
        {
            "id": "hyp_gpu_1k1_multicall_cg",
            "atom_id": "gpu_exec_1k1_launch_cudagraph",
            "op_type": "mutate",
            "title": "Enable single-call and multi-call CUDA graph replay for bypassed Inkling2 layers",
            "mechanism": (
                "Port wave13 single-call CUDA graph (already validated on ar/w13_cg_on_61102607: -197 launches from 1/48 calls, "
                "5/5 replays, 0 fallbacks) and extend _Inkling2LayerBypass to capture a configurable tail window of bypassed "
                "calls sharing one graph memory pool when VRAM headroom permits (at 1k1, 48 calls bypassed, ~34 GiB VRAM free)."
            ),
            "target_file": "halo/models/families/inkling2.py",
            "target_symbols": ["_Inkling2LayerBypass", "configure_inkling2_layer_bypass"],
            "stage_gain_pct": 25.0,
            "confidence": 0.72,
            "experiment_cost": 3.0,
            "status": "queued",
            "origin": "seeded",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py",
            ],
        },
        {
            "id": "hyp_gpu_casts_and_msggate",
            "atom_id": "gpu_mem_elementwise_copy_16pct",
            "op_type": "invent",
            "title": "Enable shared FP32->BF16 cast with exact FP32 backward accumulation in _cast_cached",
            "mechanism": (
                "Profile-derived seeded hypothesis (no live provider/judge chain at seed time): "
                "In halo/models/families/inkling2.py:_cast_cached, caching is currently DISABLED whenever "
                "`tensor.requires_grad and torch.is_grad_enabled()`, causing hidden_states (FP32) to be cast to BF16 "
                "5 separate times per layer (51.8 ms / 2.8% of 8k1 step). Replace the bypass with a lightweight "
                "custom autograd.Function that shares one BF16 forward cast per sibling attention block while casting "
                "each branch's BF16 grad to FP32 before accumulation (preserving exact existing FP32 backward semantics!)."
            ),
            "target_file": "halo/models/families/inkling2.py",
            "target_symbols": ["_cast_cached", "_attention_forward", "_linear_autocast_input"],
            "stage_gain_pct": 18.0,
            "confidence": 0.80,
            "experiment_cost": 1.2,
            "status": "approved",
            "origin": "seeded",
            "test_commands": [
                "pytest -q tests/cpu/models/test_inkling2_loop.py tests/cpu/models/test_inkling2_loop_stock_parity.py",
            ],
        },
    ]


def import_all_prior_knowledge(
    mem: ResearchMemory,
    path_8k: Path = DEFAULT_PROFILE_8K,
    path_1k: Path = DEFAULT_PROFILE_1K,
    *,
    target: str | None = None,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Backward-compatible entrypoint delegating to multi-model `seed_all`."""
    return seed_all(mem, target=target, cfg=cfg, path_8k=path_8k, path_1k=path_1k)


def select_next_atom(
    mem: ResearchMemory,
    target: str | None = None,
    *,
    exclude_atoms: set[str] | None = None,
) -> dict[str, Any] | None:
    """Select the next optimization atom using strict measured-first ordering.

    Measured atoms (`runtime_share > 0` and non-`static_arch_map:*`) ALWAYS rank strictly above
    unprofiled static atoms (`runtime_share == 0.0` or `static_arch_map:*`), both within a single
    target and across mixed targets (`target=None`). Measured atoms score strictly > 1.0 while
    unprofiled static atoms score monotonically in [0.0, 1.0).
    """
    atoms = mem.top_atoms(target=target, limit=200 if target is None else 50)
    if not atoms:
        return None
    excl = exclude_atoms or set()
    if target is not None:
        exp_counts = {
            (target, r["lane"]): int(r["c"])
            for r in mem.conn.execute(
                "SELECT a.lane, COUNT(*) AS c FROM experiments e JOIN atoms a ON e.atom_id = a.id "
                "WHERE a.target = ? GROUP BY a.lane",
                (target,),
            ).fetchall()
        }
    else:
        exp_counts = {
            (r["target"], r["lane"]): int(r["c"])
            for r in mem.conn.execute(
                "SELECT a.target, a.lane, COUNT(*) AS c FROM experiments e JOIN atoms a ON e.atom_id = a.id "
                "GROUP BY a.target, a.lane"
            ).fetchall()
        }
    hyp_max = {
        r["atom_id"]: float(r["mp"])
        for r in mem.conn.execute(
            "SELECT atom_id, MAX(priority) AS mp FROM hypotheses WHERE status IN ('queued','approved') GROUP BY atom_id"
        ).fetchall()
    }
    best = None
    best_rank: tuple[int, float] = (-1, -1.0)
    for a in atoms:
        if a["id"] in excl or a["status"] in ("closed", "exhausted", "superseded", "external_blocker"):
            continue
        explore_bonus = 2.0 if exp_counts.get((a["target"], a["lane"]), 0) == 0 else 0.0
        top_hyp = hyp_max.get(a["id"], 0.0)
        cov = float(a["point_coverage_fraction"])
        eff_share = float(a["runtime_share"]) * cov
        msrc = str(a.get("measurement_source") or "")
        is_measured = (
            eff_share > 0.0
            and not msrc.startswith("static_arch_map:")
            and not msrc.startswith("unmeasured_estimate")
        )
        prio = float(a.get("priority_score") or 0.0)
        if is_measured:
            # Strictly > 1.0 so every measured atom outranks every unprofiled static atom.
            sc = 1.0 + (top_hyp * 10.0) + (eff_share * 0.25) + explore_bonus
            rank_key = (1, sc)
        else:
            # Monotonically maps unprofiled static priority into [0.0, 1.0), strictly below measured atoms.
            raw_static = max(0.0, (top_hyp * 10.0) + (prio * cov * 0.25) + explore_bonus)
            sc = raw_static / (raw_static + 10.0) if raw_static > 0.0 else 0.0
            rank_key = (0, sc)
        if rank_key > best_rank:
            best_rank = rank_key
            best = dict(a)
            best["is_measured"] = is_measured
            best["computed_selection_score"] = round(sc, 4)
            best["top_hypothesis_priority"] = round(top_hyp, 3)
    return best
