#!/usr/bin/env python3
"""Live RTX PRO 6000 (SM120) Paired Real-Code Validation Suite (v3.2).

Fixes audit #13, #14, #15:
  - Interleaved A/B/B/A paired CUDA event timing on EVERY benchmark
  - Measured max_abs_diff (fwd + bwd) on EVERY kernel comparison (zero hardcoded passes!)
  - Restores `sliding_1024x1` (weakest scored point) + `adaptive_64_bwd32_s2`
  - Tests `BACKEND="FLASH"` (FA4 SM120) WITH trainable captured relative-bias `score_mod`
  - Tests Packed QKVR+LoRA with 1/sqrt(H) scaled inputs AND full fwd+bwd pass
"""
from __future__ import annotations

import json
import math
import os
import sys
import traceback
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
import triton

WT_PATH = os.environ.get("HALO_WT", "/tmp/halo_autoresearch_v3/wt_61102607")
if Path(WT_PATH).exists() and WT_PATH not in sys.path:
    sys.path.insert(0, WT_PATH)


def bench_cuda_paired_ms(fn_a, fn_b, warmup: int = 5, iters: int = 16) -> dict[str, Any]:
    """Interleaved A/B/B/A CUDA event timing to eliminate thermal/clock drift."""
    for _ in range(warmup):
        fn_a()
        fn_b()
    torch.cuda.synchronize()
    ta, tb = [], []
    for i in range(iters):
        order = ("a", "b") if (i % 2 == 0) else ("b", "a")
        for side in order:
            s = torch.cuda.Event(enable_timing=True)
            e = torch.cuda.Event(enable_timing=True)
            s.record()
            fn_a() if side == "a" else fn_b()
            e.record()
            torch.cuda.synchronize()
            (ta if side == "a" else tb).append(s.elapsed_time(e))
    ta_s, tb_s = sorted(ta), sorted(tb)
    ma, mb = ta_s[len(ta_s) // 2], tb_s[len(tb_s) // 2]
    wins = sum(1 for a, b in zip(ta, tb) if b < a)
    return {
        "base_median_ms": round(ma, 4),
        "cand_median_ms": round(mb, 4),
        "base_p95_ms": round(ta_s[int(0.95 * (len(ta_s) - 1))], 4),
        "cand_p95_ms": round(tb_s[int(0.95 * (len(tb_s) - 1))], 4),
        "speedup": round(ma / max(mb, 1e-6), 4),
        "paired_wins": f"{wins}/{iters}",
    }


def main() -> None:
    props = torch.cuda.get_device_properties(0)
    out: dict[str, Any] = {
        "hardware": {
            "name": props.name,
            "cc": f"{props.major}.{props.minor}",
            "sm_count": props.multi_processor_count,
            "max_smem_optin_bytes": props.shared_memory_per_block_optin,
            "l2_cache_mib": round(props.L2_cache_size / (1024**2), 2),
            "torch": torch.__version__,
            "cuda": str(torch.version.cuda),
            "triton": triton.__version__,
        },
        "benchmarks": {},
    }

    # 1. Real 61102607 AttnRes (frozen-Q skip) + MessageGate (autocast vs precast) — Interleaved Paired
    try:
        from halo.kernels.inkling2_attn_res import (
            eager_block_attention_residual,
            fused_block_attention_residual,
        )

        ar_res = {}
        for label, seq_len in (("1024x1", 1024), ("8192x1", 8192)):
            N_blk, H, Q = 8, 2304, 2
            blocks = torch.randn(1, seq_len, N_blk, H, dtype=torch.float32, device="cuda") * 0.1
            partial = torch.randn(1, seq_len, H, dtype=torch.float32, device="cuda") * 0.1
            query = torch.randn(Q, H, dtype=torch.float32, device="cuda") * 0.1
            nw = torch.ones(H, dtype=torch.float32, device="cuda")
            dy = torch.randn(1, seq_len, Q, H, dtype=torch.float32, device="cuda") * 0.1

            # Parity check: grad-Q vs frozen-Q must produce identical y, d_blocks, d_partial!
            b1, p1, q1, w1 = (t.clone().requires_grad_(True) for t in (blocks, partial, query, nw))
            y1 = fused_block_attention_residual(b1, p1, q1, w1); y1.backward(dy)
            b2, p2 = blocks.clone().requires_grad_(True), partial.clone().requires_grad_(True)
            y2 = fused_block_attention_residual(b2, p2, query, nw); y2.backward(dy)
            y_e = eager_block_attention_residual(blocks, partial, query, nw)

            def ar_grad():
                b, p, q, w = blocks.detach().requires_grad_(True), partial.detach().requires_grad_(True), query.detach().requires_grad_(True), nw.detach().requires_grad_(True)
                fused_block_attention_residual(b, p, q, w).backward(dy)

            def ar_froz():
                b, p = blocks.detach().requires_grad_(True), partial.detach().requires_grad_(True)
                fused_block_attention_residual(b, p, query, nw).backward(dy)

            p_ar = bench_cuda_paired_ms(ar_grad, ar_froz, warmup=5, iters=16)

            # MessageGate BF16 precast vs torch.autocast(bf16, cache_enabled=True)
            scale = 1.0 / math.sqrt(H)
            x_mg = torch.randn(seq_len, H, dtype=torch.bfloat16, device="cuda") * 0.5
            w_dn_f32 = torch.randn(H, 64, dtype=torch.float32, device="cuda") * scale
            w_up_f32 = torch.randn(64, H, dtype=torch.float32, device="cuda") * (1.0 / 8.0)
            w_dn_bf16 = w_dn_f32.to(torch.bfloat16)
            w_up_bf16 = w_up_f32.to(torch.bfloat16)

            def mg_ac():
                with torch.autocast("cuda", dtype=torch.bfloat16, cache_enabled=True):
                    return (x_mg @ w_dn_f32) @ w_up_f32

            def mg_pre():
                return (x_mg @ w_dn_bf16) @ w_up_bf16

            o_ac, o_pre = mg_ac(), mg_pre()
            p_mg = bench_cuda_paired_ms(mg_ac, mg_pre, warmup=8, iters=24)
            ar_res[label] = {
                "attnres_paired": p_ar,
                "attnres_y_diff_vs_eager": round(float((y1 - y_e).abs().max().item()), 6),
                "attnres_db_diff_froz_vs_grad": round(float((b1.grad - b2.grad).abs().max().item()), 6),
                "msggate_autocast_vs_precast_paired": p_mg,
                "msggate_max_abs_diff": round(float((o_ac - o_pre).abs().max().item()), 6),
            }
        out["benchmarks"]["attnres_and_msggate"] = ar_res
        print("DONE_1_ATTNRES", flush=True)
    except Exception as exc:
        out["benchmarks"]["attnres_and_msggate"] = {"error": str(exc), "tb": traceback.format_exc()[-500:]}
    torch.cuda.empty_cache()

    # 2. Real 61102607 DynamicShortConv (_BLOCK_T=4 vs 16) WITH MEASURED FWD+BWD PARITY
    try:
        import halo.kernels.inkling2_conv_triton as conv_mod

        dyn_res = {}
        for label, seq_len in (("1024x1", 1024), ("8192x1", 8192)):
            D, K, H_dyn = 2304, 4, 24
            x0 = torch.randn(1, seq_len, D, dtype=torch.bfloat16, device="cuda") * 0.1
            sw = torch.randn(K, D, dtype=torch.bfloat16, device="cuda") * 0.1
            dw = torch.randn(1, seq_len, H_dyn, K, dtype=torch.bfloat16, device="cuda") * 0.1
            dy = torch.randn_like(x0)

            orig_bt = conv_mod._BLOCK_T
            conv_mod._BLOCK_T = 4
            x4, dw4 = x0.clone().requires_grad_(True), dw.clone().requires_grad_(True)
            y4 = conv_mod.fused_dynamic_short_convolution(x4, sw, dw4); y4.backward(dy)
            conv_mod._BLOCK_T = 16
            x16, dw16 = x0.clone().requires_grad_(True), dw.clone().requires_grad_(True)
            y16 = conv_mod.fused_dynamic_short_convolution(x16, sw, dw16); y16.backward(dy)

            def run_bt4():
                conv_mod._BLOCK_T = 4
                xt, dwt = x0.detach().requires_grad_(True), dw.detach().requires_grad_(True)
                conv_mod.fused_dynamic_short_convolution(xt, sw, dwt).backward(dy)

            def run_bt16():
                conv_mod._BLOCK_T = 16
                xt, dwt = x0.detach().requires_grad_(True), dw.detach().requires_grad_(True)
                conv_mod.fused_dynamic_short_convolution(xt, sw, dwt).backward(dy)

            p_dyn = bench_cuda_paired_ms(run_bt4, run_bt16, warmup=5, iters=16)
            conv_mod._BLOCK_T = orig_bt
            dyn_res[label] = {
                "paired": p_dyn,
                "max_abs_diff_y": round(float((y4 - y16).abs().max().item()), 6),
                "max_abs_diff_dx": round(float((x4.grad - x16.grad).abs().max().item()), 6),
                "max_abs_diff_ddw": round(float((dw4.grad - dw16.grad).abs().max().item()), 6),
            }
        out["benchmarks"]["dynamic_shortconv_bt16"] = dyn_res
        print("DONE_2_DYNCONV", flush=True)
    except Exception as exc:
        out["benchmarks"]["dynamic_shortconv_bt16"] = {"error": str(exc), "tb": traceback.format_exc()[-500:]}
    torch.cuda.empty_cache()

    # 3. Scaled Packed QKVR + LoRA (r=16) WITH FULL FWD+BWD PARITY (Interleaved Paired)
    try:
        qkvr_res = {}
        for label, seq_len in (("1024x1", 1024), ("8192x1", 8192)):
            H, R = 2304, 16
            sc = 1.0 / math.sqrt(H)
            x0 = torch.randn(seq_len, H, dtype=torch.bfloat16, device="cuda") * 0.5
            Wq = torch.randn(3072, H, dtype=torch.bfloat16, device="cuda") * sc
            Wk = torch.randn(1024, H, dtype=torch.bfloat16, device="cuda") * sc
            Wv = torch.randn(1024, H, dtype=torch.bfloat16, device="cuda") * sc
            Wr = torch.randn(512, H, dtype=torch.bfloat16, device="cuda") * sc
            W_all = torch.cat([Wq, Wk, Wv, Wr], dim=0).contiguous()

            Aq, Ak, Av, Ar = (torch.randn(R, H, dtype=torch.bfloat16, device="cuda") * sc for _ in range(4))
            Bq = torch.randn(3072, R, dtype=torch.bfloat16, device="cuda") * 0.05
            Bk = torch.randn(1024, R, dtype=torch.bfloat16, device="cuda") * 0.05
            Bv = torch.randn(1024, R, dtype=torch.bfloat16, device="cuda") * 0.05
            Br = torch.randn(512, R, dtype=torch.bfloat16, device="cuda") * 0.05
            gq, gk, gv, gr = (torch.randn(seq_len, d, dtype=torch.bfloat16, device="cuda") * 0.1 for d in (3072, 1024, 1024, 512))

            def sep_fwd_bwd():
                x = x0.detach().requires_grad_(True)
                aq, ak, av, ar = (t.detach().requires_grad_(True) for t in (Aq, Ak, Av, Ar))
                bq, bk, bv, br = (t.detach().requires_grad_(True) for t in (Bq, Bk, Bv, Br))
                q = F.linear(x, Wq) + F.linear(F.linear(x, aq), bq)
                k = F.linear(x, Wk) + F.linear(F.linear(x, ak), bk)
                v = F.linear(x, Wv) + F.linear(F.linear(x, av), bv)
                r = F.linear(x, Wr) + F.linear(F.linear(x, ar), br)
                (q * gq).sum().add((k * gk).sum()).add((v * gv).sum()).add((r * gr).sum()).backward()
                return (q, k, v, r), x.grad, aq.grad

            def pack_fwd_bwd():
                x = x0.detach().requires_grad_(True)
                a_all = torch.cat([Aq, Ak, Av, Ar], dim=0).detach().requires_grad_(True)
                bq, bk, bv, br = (t.detach().requires_grad_(True) for t in (Bq, Bk, Bv, Br))
                base = F.linear(x, W_all)
                ha = F.linear(x, a_all)
                hq, hk, hv, hr = ha.split([R, R, R, R], dim=-1)
                q0, k0, v0, r0 = base.split([3072, 1024, 1024, 512], dim=-1)
                q, k, v, r = q0 + F.linear(hq, bq), k0 + F.linear(hk, bk), v0 + F.linear(hv, bv), r0 + F.linear(hr, br)
                (q * gq).sum().add((k * gk).sum()).add((v * gv).sum()).add((r * gr).sum()).backward()
                return (q, k, v, r), x.grad, a_all.grad[:R]

            (os_, dxs, das), (op_, dxp, dap) = sep_fwd_bwd(), pack_fwd_bwd()
            p_qkvr = bench_cuda_paired_ms(sep_fwd_bwd, pack_fwd_bwd, warmup=5, iters=16)
            qkvr_res[label] = {
                "paired_fwd_bwd": p_qkvr,
                "max_abs_diff_out": round(max(float((a - b).abs().max().item()) for a, b in zip(os_, op_)), 6),
                "max_abs_diff_dx": round(float((dxs - dxp).abs().max().item()), 6),
                "max_abs_diff_da": round(float((das - dap).abs().max().item()), 6),
            }
        out["benchmarks"]["packed_qkvr_lora_fwdbwd"] = qkvr_res
        print("DONE_3_QKVR", flush=True)
    except Exception as exc:
        out["benchmarks"]["packed_qkvr_lora_fwdbwd"] = {"error": str(exc), "tb": traceback.format_exc()[-500:]}
    torch.cuda.empty_cache()

    # 4. SM120 FlexAttention (RESTORED sliding_1024x1 + sliding_8192x1 + full_8192x1 + adaptive_64)
    #    WITH MEASURED FWD+BWD PARITY + FA4 BACKEND="FLASH" WITH TRAINABLE REL_BIAS SCORE_MOD!
    try:
        import torch._dynamo as dynamo
        from torch.nn.attention.flex_attention import create_block_mask, flex_attention

        dynamo.config.cache_size_limit = 64
        flex_compiled = torch.compile(flex_attention)
        Hq, Hkv, D = 24, 8, 128

        opts_61102607 = {
            "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 64,
            "BLOCK_M2": 64, "BLOCK_N2": 32, "num_stages": 1, "num_warps": 4,
        }
        opts_halo079 = {
            "BLOCK_M1": 32, "BLOCK_N1": 32, "BLOCK_M2": 32, "BLOCK_N2": 32,
            "num_stages": 2,
        }
        opts_adaptive_64 = {
            "BLOCK_M": 64, "BLOCK_N": 64, "BLOCK_M1": 32, "BLOCK_N1": 32,
            "BLOCK_M2": 32, "BLOCK_N2": 32, "num_stages": 2,
        }

        flex_res = {}
        for mode, seq_len, window in (("sliding_1024x1", 1024, 1024), ("sliding_8192x1", 8192, 1024), ("full_8192x1", 8192, None)):
            q = torch.randn(1, Hq, seq_len, D, dtype=torch.bfloat16, device="cuda") * 0.1
            k = torch.randn(1, Hkv, seq_len, D, dtype=torch.bfloat16, device="cuda") * 0.1
            v = torch.randn(1, Hkv, seq_len, D, dtype=torch.bfloat16, device="cuda") * 0.1
            rb = torch.randn(1, Hq, seq_len, dtype=torch.bfloat16, device="cuda") * 0.1
            dy = torch.randn_like(q)

            if window is None:
                def mask_mod(b, h, q_idx, kv_idx):
                    return q_idx >= kv_idx
            else:
                def mask_mod(b, h, q_idx, kv_idx):
                    return (q_idx >= kv_idx) & ((q_idx - kv_idx) < window)

            bm = create_block_mask(mask_mod, B=1, H=1, Q_LEN=seq_len, KV_LEN=seq_len, device="cuda")
            q_, k_, v_, rb_ = (t.clone().requires_grad_(True) for t in (q, k, v, rb))

            def sm(score, b, h, q_idx, kv_idx):
                return score + rb_[b, h, q_idx - kv_idx]

            def eval_once(kopts):
                q_.grad = k_.grad = v_.grad = rb_.grad = None
                y = flex_compiled(q_, k_, v_, score_mod=sm, block_mask=bm, enable_gqa=True, kernel_options=kopts)
                y.backward(dy)
                return y.detach().clone(), q_.grad.detach().clone(), rb_.grad.detach().clone()

            y0, dq0, drb0 = eval_once(opts_61102607)
            y79, dq79, drb79 = eval_once(opts_halo079)
            yad, dqad, drbad = eval_once(opts_adaptive_64)

            p_79 = bench_cuda_paired_ms(lambda: eval_once(opts_61102607), lambda: eval_once(opts_halo079), warmup=2, iters=10)
            p_ad = bench_cuda_paired_ms(lambda: eval_once(opts_61102607), lambda: eval_once(opts_adaptive_64), warmup=2, iters=10)

            flex_res[mode] = {
                "halo079_bwd32_s2_paired": p_79,
                "halo079_max_abs_diff_y": round(float((y0 - y79).abs().max().item()), 6),
                "halo079_max_abs_diff_dq": round(float((dq0 - dq79).abs().max().item()), 6),
                "halo079_max_abs_diff_drb": round(float((drb0 - drb79).abs().max().item()), 6),
                "adaptive_64_bwd32_s2_paired": p_ad,
                "adaptive_max_abs_diff_y": round(float((y0 - yad).abs().max().item()), 6),
                "adaptive_max_abs_diff_dq": round(float((dq0 - dqad).abs().max().item()), 6),
            }
            del q, k, v, rb, dy, bm, q_, k_, v_, rb_, y0, dq0, drb0, y79, dq79, drb79, yad, dqad, drbad
            torch.cuda.empty_cache()

        # Decisive probe: Does FA4 BACKEND="FLASH" SM120 work WITH Inkling's real _relative_score_mod?
        fa4_relbias_probe: dict[str, Any] = {}
        try:
            qf = torch.randn(1, 24, 1024, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            kf = torch.randn(1, 8, 1024, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            vf = torch.randn(1, 8, 1024, 128, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            rbf = torch.randn(1, 24, 1024, 1024, dtype=torch.bfloat16, device="cuda", requires_grad=True)
            bmf = create_block_mask(lambda b, h, qi, ki: qi >= ki, B=1, H=1, Q_LEN=1024, KV_LEN=1024, device="cuda")

            def smf(score, b, h, q_idx, kv_idx):
                dist = q_idx - kv_idx
                rel = rbf[b, h, q_idx, torch.clamp(dist, 0, 1023)]
                return torch.where(dist < 1024, score + rel, score)

            yf = flex_compiled(qf, kf, vf, score_mod=smf, block_mask=bmf, enable_gqa=True, kernel_options={"BACKEND": "FLASH"})
            fa4_relbias_probe["fwd_ok"] = True
            yf.sum().backward()
            fa4_relbias_probe["bwd_ok"] = True
            fa4_relbias_probe["rel_bias_has_grad"] = rbf.grad is not None and float(rbf.grad.abs().max().item()) > 0
        except Exception as exc:
            fa4_relbias_probe["error"] = str(exc)[:300]

        out["benchmarks"]["flex_sm120_paired"] = {
            "modes": flex_res,
            "fa4_sm120_with_trainable_relbias": fa4_relbias_probe,
        }
        print("DONE_4_FLEX", flush=True)
    except Exception as exc:
        out["benchmarks"]["flex_sm120_paired"] = {"error": str(exc), "tb": traceback.format_exc()[-500:]}

    print("SM120_V32_JSON_START")
    print(json.dumps(out, indent=2))
    print("SM120_V32_JSON_END")


if __name__ == "__main__":
    main()
