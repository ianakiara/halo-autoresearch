#!/usr/bin/env python3
"""Deterministic, pure-stdlib + ctypes T0 compiler/correctness/paired-timing harness for Halo's CPU16 C99 native_bpe engine.

Runs locally on macOS or Linux pods with ZERO external Python dependencies (`cc` + `ctypes` + stdlib only):
  1. Cold-compiles all 8 C99 TUs with Halo's exact `-std=c99 -O1/-O2 -pipe -pthread -fPIC -Wall -Wextra -Werror` flags into a fresh TemporaryDirectory (never persists `.so`), profiling per-TU wall times (`tu_compile_ms`) and serial link time (`link_ms`).
  2. Builds a deterministic, realistic BPE `tokenizer.json` supporting `--pretok-mode {o200k,cl100k,mistral}` (covering all 6 CPU16 rows: O200K/GPT-OSS/Inkling, CL100K/Qwen/Nemotron, Mistral).
  3. Measures paired interleaved A/B timings across 5 real native_bpe stages:
     - `cold_compile_ms`: cold 8-TU parallel compile + per-TU wall times (`tu_compile_ms`) + `link_ms` + Unicode LUT init
     - `load_tokenizer_ms`: `hbpe_load_tokenizer` JSON parse + merge hash table build (16 threads)
     - `snappy_ms`: `hbpe_snappy_decompress` on realistic Parquet-sized 64 KiB text pages (4 MiB total) + SHA-256 parity
     - `tokenize_batch_ms`: `hbpe_tokenize_batch` on diverse ASCII + UTF-8 + code + prose rows (16 threads)
     - `pack_bfd_ms`: `hbpe_pack_bfd` (`seq_length=4096, batch_size=1000`, incl. ties & >4096 truncation, 16 threads)
  4. Asserts BIT-EXACT SHA-256 digest equality against the baseline on EVERY output buffer (`snappy_out_sha256`, `tok_ids_sha256`, `tok_offsets_sha256`, `bfd_ids_sha256`, `bfd_seq_lens_sha256`, `num_bins`, `total_tokens`, `num_fallback`, `num_rejected`).
"""
from __future__ import annotations

import argparse
import base64
import ctypes
import hashlib
import json
import os
import random
import re
import shutil
import statistics as st
import subprocess
import sys
import tempfile
import threading
import time
import zlib
from pathlib import Path
from typing import Any

from benchmarks import paired_stats

DEFAULT_HALO_REPO = Path("./halo")
DEFAULT_BASE_REF = "7cddea44"

_DEFAULT_TU_SPECS = (
    ("hbpe_json_parse.c", "-O1"),
    ("hbpe_json_build.c", "-O1"),
    ("hbpe_pretok.c", "-O2"),
    ("hbpe_bpe_core.c", "-O2"),
    ("hbpe_bpe_batch.c", "-O1"),
    ("hbpe_snappy.c", "-O2"),
    ("hbpe_parquet.c", "-O1"),
    ("hbpe_bfd.c", "-O1"),
)

# Exact regex patterns matched by `halo/data/pipeline/native_bpe/csrc/hbpe_json_parse.c`
PRETOK_REGEXES: dict[str, str] = {
    "o200k": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*(?i:'s|'t|'re|'ve|'m|'ll|'d)?"
        r"|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "cl100k": (
        r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}"
        r"| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
    "mistral": (
        r"[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+"
        r"|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*"
        r"|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+"
    ),
}

_SNAPPY_PAGE_BYTES = 65536
_SNAPPY_DISTINCT_PAGES = 8
_SNAPPY_TOTAL_PAGES = 64


class _CTokResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.c_void_p),
        ("flat_offsets64", ctypes.c_void_p),
        ("flat_offsets32", ctypes.c_void_p),
        ("fallback_indices", ctypes.POINTER(ctypes.c_int64)),
        ("row_status", ctypes.POINTER(ctypes.c_uint8)),
        ("row_out_lens", ctypes.POINTER(ctypes.c_int64)),
        ("fb_data", ctypes.c_void_p),
        ("fb_offsets", ctypes.c_void_p),
        ("fb_data_bytes", ctypes.c_int64),
        ("num_rows", ctypes.c_int64),
        ("num_out_rows", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("num_fallback", ctypes.c_int64),
        ("num_rejected", ctypes.c_int64),
        ("large_offsets", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


class _CPackResult(ctypes.Structure):
    _fields_ = [
        ("flat_ids", ctypes.c_void_p),
        ("flat_ids_offsets", ctypes.c_void_p),
        ("flat_seq_lengths", ctypes.c_void_p),
        ("flat_seq_offsets", ctypes.c_void_p),
        ("num_bins", ctypes.c_int64),
        ("total_tokens", ctypes.c_int64),
        ("total_pieces", ctypes.c_int64),
        ("ids_large_offsets", ctypes.c_int32),
        ("seq_large_offsets", ctypes.c_int32),
        ("err", ctypes.c_int32),
    ]


def _find_compiler() -> str:
    cc = os.environ.get("CC")
    if cc and shutil.which(cc):
        return cc
    for cand in ("gcc", "clang", "cc"):
        found = shutil.which(cand)
        if found:
            return found
    raise RuntimeError("No C compiler (gcc/clang/cc) found in PATH")


def _extract_tu_specs(engine_py_path: Path) -> list[tuple[str, str]]:
    """Read `_TU_SPECS` from the target worktree's `engine.py` so compile-split / flag patches are respected."""
    if not engine_py_path.exists():
        return list(_DEFAULT_TU_SPECS)
    txt = engine_py_path.read_text(encoding="utf-8", errors="ignore")
    m = re.search(r"_TU_SPECS\s*=\s*\((.*?)\n\)", txt, re.DOTALL)
    if not m:
        return list(_DEFAULT_TU_SPECS)
    pairs = re.findall(r'\(\s*"([^"]+\.c)"\s*,\s*"([^"]+)"\s*\)', m.group(1))
    return pairs if pairs else list(_DEFAULT_TU_SPECS)


def _extract_unicode_lut_b64(lut_py_path: Path) -> str:
    txt = lut_py_path.read_text(encoding="utf-8")
    m = re.search(r'_UNICODE16_LUT_ZLIB_B64\s*=\s*(?:\(\s*)?((?:"[^"]*"\s*)+)', txt, re.DOTALL)
    if not m:
        raise RuntimeError(f"Could not extract _UNICODE16_LUT_ZLIB_B64 from {lut_py_path}")
    return "".join(re.findall(r'"([^"]*)"', m.group(1)))


def _bind_lib(lib: ctypes.CDLL) -> ctypes.CDLL:
    lib.hbpe_init_unicode_lut.argtypes = [ctypes.c_void_p, ctypes.c_size_t, ctypes.c_void_p, ctypes.c_size_t]
    lib.hbpe_init_unicode_lut.restype = ctypes.c_int
    lib.hbpe_load_tokenizer.argtypes = [ctypes.c_char_p, ctypes.c_int32, ctypes.c_char_p, ctypes.c_size_t]
    lib.hbpe_load_tokenizer.restype = ctypes.c_void_p
    lib.hbpe_free_tokenizer.argtypes = [ctypes.c_void_p]
    lib.hbpe_free_tokenizer.restype = None
    lib.hbpe_tokenize_batch.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_tokenize_batch.restype = ctypes.POINTER(_CTokResult)
    lib.hbpe_free_tok_result.argtypes = [ctypes.POINTER(_CTokResult), ctypes.c_int]
    lib.hbpe_free_tok_result.restype = None
    lib.hbpe_pack_bfd.argtypes = [
        ctypes.c_void_p,
        ctypes.c_void_p,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int64,
        ctypes.c_int32,
        ctypes.c_int32,
        ctypes.c_int32,
    ]
    lib.hbpe_pack_bfd.restype = ctypes.POINTER(_CPackResult)
    lib.hbpe_free_pack_result.argtypes = [ctypes.POINTER(_CPackResult), ctypes.c_int]
    lib.hbpe_free_pack_result.restype = None
    lib.hbpe_snappy_decompress.argtypes = [
        ctypes.c_void_p,
        ctypes.c_size_t,
        ctypes.c_void_p,
        ctypes.c_size_t,
    ]
    lib.hbpe_snappy_decompress.restype = ctypes.c_int
    return lib


def _compile_and_load_native_bpe_profiled(
    wt_root: Path,
    *,
    compiler: str,
    werror: bool = True,
) -> tuple[ctypes.CDLL, tempfile.TemporaryDirectory[str], dict[str, Any]]:
    """Cold-compile `halo/data/pipeline/native_bpe/csrc/*.c` concurrently while profiling per-TU wall times & link time."""
    nb_dir = wt_root / "halo" / "data" / "pipeline" / "native_bpe"
    csrc_dir = nb_dir / "csrc"
    tu_specs = _extract_tu_specs(nb_dir / "engine.py")
    lut_b64 = _extract_unicode_lut_b64(nb_dir / "unicode_lut.py")
    raw_lut = zlib.decompress(base64.b64decode(lut_b64))
    if len(raw_lut) != 4352 + 36864:
        raise RuntimeError(f"Unexpected unicode LUT size: {len(raw_lut)}")

    tmpdir = tempfile.TemporaryDirectory(prefix="ar_cpu16_t0_")
    tmp_path = Path(tmpdir.name)
    t0 = time.perf_counter()

    tu_times: dict[str, float] = {}
    errors: list[str] = []
    lock = threading.Lock()
    obj_paths: list[str] = []
    threads: list[threading.Thread] = []

    def _wait_tu(src_name: str, cmd: list[str], proc: subprocess.Popen[str], t_start: float) -> None:
        _, stderr = proc.communicate()
        elapsed_ms = (time.perf_counter() - t_start) * 1000.0
        with lock:
            tu_times[src_name] = round(elapsed_ms, 3)
            if proc.returncode != 0:
                errors.append(f"{' '.join(cmd)} -> rc={proc.returncode}\n{stderr[:600]}")

    for src_name, opt_flag in tu_specs:
        c_path = csrc_dir / src_name
        o_path = tmp_path / src_name.replace(".c", ".o")
        obj_paths.append(str(o_path))
        cmd = [
            compiler,
            "-std=c99",
            opt_flag,
            "-pipe",
            "-pthread",
            "-fPIC",
            "-Wall",
            "-Wextra",
            *(("-Werror",) if werror else ()),
            "-I",
            str(csrc_dir),
            "-c",
            str(c_path),
            "-o",
            str(o_path),
        ]
        t_start = time.perf_counter()
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        th = threading.Thread(target=_wait_tu, args=(src_name, cmd, proc, t_start), daemon=True)
        th.start()
        threads.append(th)

    for th in threads:
        th.join()
    parallel_compile_ms = (time.perf_counter() - t0) * 1000.0
    if errors:
        tmpdir.cleanup()
        raise RuntimeError("C99 compile failed:\n" + "\n".join(errors))

    t_link0 = time.perf_counter()
    so_path = tmp_path / "libnative_bpe.so"
    link_cmd = [compiler, "-pthread", "-shared", *obj_paths, "-o", str(so_path)]
    lres = subprocess.run(link_cmd, capture_output=True, text=True, check=False)
    link_ms = (time.perf_counter() - t_link0) * 1000.0
    if lres.returncode != 0:
        tmpdir.cleanup()
        raise RuntimeError(f"Link failed: {lres.stderr[:600]}")

    t_dl0 = time.perf_counter()
    lib = _bind_lib(ctypes.CDLL(str(so_path)))
    s1 = (ctypes.c_uint8 * 4352).from_buffer_copy(raw_lut[:4352])
    s2 = (ctypes.c_uint8 * 36864).from_buffer_copy(raw_lut[4352:])
    if not lib.hbpe_init_unicode_lut(s1, 4352, s2, 36864):
        tmpdir.cleanup()
        raise RuntimeError("hbpe_init_unicode_lut returned 0")
    dlopen_lut_ms = (time.perf_counter() - t_dl0) * 1000.0
    compile_ms = (time.perf_counter() - t0) * 1000.0

    ordered_tu_ms = {src_name: tu_times[src_name] for src_name, _ in tu_specs}
    tu_opt_flags = {src_name: opt_flag for src_name, opt_flag in tu_specs}
    critical_path_tu = max(ordered_tu_ms, key=lambda k: ordered_tu_ms[k]) if ordered_tu_ms else ""
    profile: dict[str, Any] = {
        "tu_count": len(tu_specs),
        "tu_compile_ms": ordered_tu_ms,
        "tu_opt_flags": tu_opt_flags,
        "parallel_compile_ms": round(parallel_compile_ms, 3),
        "link_ms": round(link_ms, 3),
        "dlopen_lut_ms": round(dlopen_lut_ms, 3),
        "cold_compile_ms": round(compile_ms, 3),
        "critical_path_tu": critical_path_tu,
        "critical_path_tu_ms": ordered_tu_ms.get(critical_path_tu, 0.0),
    }
    return lib, tmpdir, profile


def compile_and_load_native_bpe(
    wt_root: Path,
    *,
    compiler: str,
    werror: bool = True,
    profile_out: dict[str, Any] | None = None,
) -> tuple[ctypes.CDLL, tempfile.TemporaryDirectory[str], float, int]:
    """Cold-compile `halo/data/pipeline/native_bpe/csrc/*.c` exactly as `engine.py` does. Returns `(lib, tmpdir, compile_ms, tu_count)`."""
    lib, tmpdir, profile = _compile_and_load_native_bpe_profiled(wt_root, compiler=compiler, werror=werror)
    if profile_out is not None:
        profile_out.update(profile)
    return lib, tmpdir, float(profile["cold_compile_ms"]), int(profile["tu_count"])


def profile_tu_compile_times(
    wt_root: Path,
    *,
    compiler: str | None = None,
    werror: bool = True,
    repeats: int = 3,
) -> dict[str, Any]:
    """Profile per-TU cold-compile wall times and serial link time across `repeats` fresh compiles."""
    cc = compiler or _find_compiler()
    runs: list[dict[str, Any]] = []
    for _ in range(max(1, repeats)):
        _lib, tmpdir, prof = _compile_and_load_native_bpe_profiled(wt_root, compiler=cc, werror=werror)
        tmpdir.cleanup()
        runs.append(prof)
    tu_names = list(runs[0]["tu_compile_ms"].keys())
    tu_medians = {tu: round(st.median([r["tu_compile_ms"][tu] for r in runs]), 3) for tu in tu_names}
    crit_tu = max(tu_medians, key=lambda k: tu_medians[k]) if tu_medians else ""
    return {
        "compiler": cc,
        "repeats": len(runs),
        "tu_count": runs[0]["tu_count"],
        "tu_opt_flags": runs[0]["tu_opt_flags"],
        "tu_compile_ms": tu_medians,
        "link_ms": round(st.median([r["link_ms"] for r in runs]), 3),
        "dlopen_lut_ms": round(st.median([r["dlopen_lut_ms"] for r in runs]), 3),
        "parallel_compile_ms": round(st.median([r["parallel_compile_ms"] for r in runs]), 3),
        "cold_compile_ms": round(st.median([r["cold_compile_ms"] for r in runs]), 3),
        "critical_path_tu": crit_tu,
        "critical_path_tu_ms": tu_medians.get(crit_tu, 0.0),
    }


def _snappy_encode_varint(n: int) -> bytes:
    if n < 0:
        raise ValueError("Snappy uncompressed length must be non-negative")
    out = bytearray()
    while True:
        b = n & 0x7F
        n >>= 7
        if n:
            out.append(b | 0x80)
        else:
            out.append(b)
            break
    return bytes(out)


def _snappy_emit_literal(out: bytearray, lit: bytes | memoryview) -> None:
    lit_len = len(lit)
    if lit_len == 0:
        return
    lm1 = lit_len - 1
    if lm1 < 60:
        out.append(lm1 << 2)
    elif lm1 <= 0xFF:
        out.append(60 << 2)
        out.append(lm1)
    elif lm1 <= 0xFFFF:
        out.append(61 << 2)
        out.extend(lm1.to_bytes(2, "little"))
    elif lm1 <= 0xFFFFFF:
        out.append(62 << 2)
        out.extend(lm1.to_bytes(3, "little"))
    else:
        out.append(63 << 2)
        out.extend(lm1.to_bytes(4, "little"))
    out.extend(lit)


def _snappy_emit_copy(out: bytearray, offset: int, length: int, *, force_copy4: bool = False) -> None:
    if offset <= 0 or length <= 0:
        raise ValueError(f"Invalid Snappy copy offset={offset}, length={length}")
    rem = length
    while rem > 0:
        if force_copy4 and rem <= 64:
            chunk = rem
            out.append(((chunk - 1) << 2) | 3)
            out.extend(offset.to_bytes(4, "little"))
            rem -= chunk
            force_copy4 = False
        elif not force_copy4 and 4 <= rem <= 11 and offset <= 2047:
            out.append(((offset >> 8) << 5) | ((rem - 4) << 2) | 1)
            out.append(offset & 0xFF)
            rem = 0
        elif not force_copy4 and offset <= 65535:
            chunk = 64 if rem > 64 else rem
            if rem > 64 and rem - 64 < 4:
                chunk = 60
            out.append(((chunk - 1) << 2) | 2)
            out.extend(offset.to_bytes(2, "little"))
            rem -= chunk
        else:
            chunk = 64 if rem > 64 else rem
            out.append(((chunk - 1) << 2) | 3)
            out.extend(offset.to_bytes(4, "little"))
            rem -= chunk


def snappy_compress_block(raw: bytes) -> bytes:
    """Pure-Python standard Snappy block compressor exercising literal + copy-1/2/4 + RLE/overlap paths."""
    n = len(raw)
    out = bytearray(_snappy_encode_varint(n))
    if n == 0:
        return bytes(out)
    if n < 4:
        _snappy_emit_literal(out, raw)
        return bytes(out)

    mv = memoryview(raw)
    table: dict[bytes, int] = {}
    ip = 0
    next_emit = 0
    copy_idx = 0
    limit = n - 4

    while ip <= limit:
        # Check for single-byte RLE run first to exercise offset==1 memset path
        if ip > 0 and raw[ip] == raw[ip - 1] and raw[ip + 1] == raw[ip] and raw[ip + 2] == raw[ip] and raw[ip + 3] == raw[ip]:
            run_end = ip + 4
            b0 = raw[ip]
            while run_end < n and raw[run_end] == b0:
                run_end += 1
            if ip > next_emit:
                _snappy_emit_literal(out, mv[next_emit:ip])
            _snappy_emit_copy(out, 1, run_end - ip)
            ip = run_end
            next_emit = ip
            continue

        key = raw[ip : ip + 4]
        prev = table.get(key)
        table[key] = ip
        if prev is not None and ip - prev <= 65535:
            offset = ip - prev
            mlen = 4
            # Allow overlapping matches (offset < mlen) as permitted by Snappy spec
            while ip + mlen < n and raw[prev + mlen] == raw[ip + mlen]:
                mlen += 1
            if ip > next_emit:
                _snappy_emit_literal(out, mv[next_emit:ip])
            copy_idx += 1
            force_c4 = (copy_idx % 64 == 0) and (offset > 2047)
            _snappy_emit_copy(out, offset, mlen, force_copy4=force_c4)
            ip += mlen
            next_emit = ip
            if ip <= limit:
                table[raw[ip - 2 : ip + 2]] = ip - 2
                table[raw[ip - 1 : ip + 3]] = ip - 1
        else:
            ip += 1

    if next_emit < n:
        _snappy_emit_literal(out, mv[next_emit:n])
    return bytes(out)


def snappy_decompress_block_py(comp: bytes, expected_len: int | None = None) -> bytes:
    """Pure-Python reference Snappy block decompressor (mirrors `hbpe_snappy.c`) for hermetic tests."""
    ip = 0
    in_len = len(comp)
    ulen = 0
    shift = 0
    while True:
        if ip >= in_len or shift > 28:
            raise ValueError("Invalid Snappy varint header")
        b = comp[ip]
        ip += 1
        ulen |= (b & 0x7F) << shift
        if (b & 0x80) == 0:
            break
        shift += 7
    if expected_len is not None and ulen != expected_len:
        raise ValueError(f"Snappy length mismatch: header={ulen} expected={expected_len}")

    out = bytearray()
    while ip < in_len:
        tag = comp[ip]
        ip += 1
        et = tag & 0x03
        if et == 0:
            lm1 = (tag >> 2) & 0x3F
            if lm1 < 60:
                lit_len = lm1 + 1
            else:
                extra = lm1 - 59
                if ip + extra > in_len:
                    raise ValueError("Truncated Snappy literal length")
                lit_len = int.from_bytes(comp[ip : ip + extra], "little") + 1
                ip += extra
            if ip + lit_len > in_len or len(out) + lit_len > ulen:
                raise ValueError("Truncated or overflowing Snappy literal")
            out.extend(comp[ip : ip + lit_len])
            ip += lit_len
        else:
            if et == 1:
                if ip >= in_len:
                    raise ValueError("Truncated Snappy copy-1")
                copy_len = ((tag >> 2) & 0x07) + 4
                offset = ((tag & 0xE0) << 3) | comp[ip]
                ip += 1
            elif et == 2:
                if ip + 2 > in_len:
                    raise ValueError("Truncated Snappy copy-2")
                copy_len = (tag >> 2) + 1
                offset = int.from_bytes(comp[ip : ip + 2], "little")
                ip += 2
            else:
                if ip + 4 > in_len:
                    raise ValueError("Truncated Snappy copy-4")
                copy_len = (tag >> 2) + 1
                offset = int.from_bytes(comp[ip : ip + 4], "little")
                ip += 4
            if offset == 0 or offset > len(out) or len(out) + copy_len > ulen:
                raise ValueError(f"Invalid Snappy copy offset={offset}, copy_len={copy_len}, out={len(out)}")
            if offset >= copy_len:
                start = len(out) - offset
                out.extend(out[start : start + copy_len])
            elif offset == 1:
                out.extend(bytes([out[-1]]) * copy_len)
            else:
                start = len(out) - offset
                for k in range(copy_len):
                    out.append(out[start + k])
    if len(out) != ulen:
        raise ValueError(f"Snappy decoded length {len(out)} != header {ulen}")
    return bytes(out)


def build_snappy_test_pages(
    *,
    num_distinct: int = _SNAPPY_DISTINCT_PAGES,
    page_bytes: int = _SNAPPY_PAGE_BYTES,
    total_pages: int = _SNAPPY_TOTAL_PAGES,
) -> tuple[list[tuple[bytes, int]], str, int]:
    """Build realistic Parquet-sized 64 KiB Snappy-compressed text pages + expected SHA-256 over all decompressed bytes."""
    rng = random.Random(20261211)
    fragments = [
        b"The transformer attention layer reads Parquet V1 Snappy-compressed UTF-8 text pages at high throughput. ",
        b"def hbpe_tokenize_parquet_bfd(path, seq_len=4096): return pack_bfd(decode_snappy(pages)) # deterministic\n",
        "Caf\u00e9 r\u00e9sum\u00e9 na\u00efve \u00fcber M\u00fcnchen \u2014 fineweb-edu multilingual prose, numbers 3.1415926535 and JSON {\"k\":\"v\"}. ".encode("utf-8"),
        b"================================================================================\n",
        b"abcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabcabc\n",
        b"struct hbpe_pq_page_t { uint32_t comp_size; uint32_t raw_size; uint8_t codec; };     \n",
    ]
    distinct_comp: list[tuple[bytes, int]] = []
    distinct_raw: list[bytes] = []
    for p_idx in range(num_distinct):
        buf = bytearray()
        # Mix deterministic structured text, RLE padding, and overlapping short patterns per 64 KiB page
        while len(buf) < page_bytes:
            pick = (p_idx + rng.randrange(len(fragments))) % len(fragments)
            buf.extend(fragments[pick])
            if rng.randrange(7) == 0:
                buf.extend(f"row={p_idx}:{len(buf)} token_count={rng.randint(16, 4096)}\n".encode("ascii"))
        raw_page = bytes(buf[:page_bytes])
        distinct_raw.append(raw_page)
        distinct_comp.append((snappy_compress_block(raw_page), page_bytes))

    pages: list[tuple[bytes, int]] = []
    h = hashlib.sha256()
    for i in range(total_pages):
        idx = i % num_distinct
        pages.append(distinct_comp[idx])
        h.update(distinct_raw[idx])
    return pages, h.hexdigest()[:16], total_pages * page_bytes


def _bytes_to_unicode() -> dict[int, str]:
    bs = list(range(ord("!"), ord("~") + 1)) + list(range(ord("¡"), ord("¬") + 1)) + list(range(ord("®"), ord("ÿ") + 1))
    cs = list(bs)
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {b: chr(c) for b, c in zip(bs, cs, strict=True)}


def build_synthetic_bpe_tokenizer_json(
    out_path: Path,
    *,
    num_merges: int = 16384,
    pretok_mode: str = "o200k",
) -> Path:
    """Build a realistic byte-level BPE `tokenizer.json` for `pretok_mode` in `{o200k, cl100k, mistral}` deterministically."""
    if pretok_mode not in PRETOK_REGEXES:
        raise ValueError(f"Unsupported pretok_mode={pretok_mode!r}; expected one of {sorted(PRETOK_REGEXES)}")
    b2u = _bytes_to_unicode()
    vocab: dict[str, int] = {}
    for b in range(256):
        vocab[b2u[b]] = b

    # Seed realistic English/code subwords and hierarchical merges deterministically
    sp = b2u[ord(" ")]
    base_words = [
        "the", "and", "for", "that", "with", "this", "from", "have", "which", "token",
        "model", "batch", "layer", "kernel", "memory", "thread", "cache", "buffer", "offset",
        "return", "struct", "static", "inline", "uint32", "int64", "malloc", "memcpy", "hash",
        "function", "transformer", "attention", "sequence", "packing", "parquet", "snappy",
        "optimization", "benchmark", "deterministic", "parallel", "vector", "matrix", "scalar",
        "science", "history", "language", "education", "algorithm", "computing", "system",
        "data", "text", "word", "line", "file", "code", "loop", "fast", "pack", "sort",
        "tree", "node", "leaf", "root", "size", "length", "count", "index", "value", "table",
    ]
    # High-priority subword merges that exercise o200k vs cl100k vs mistral pre-tokenizer boundaries
    # (contractions 's/'t/'re/..., slash runs //, CamelCase boundary eW in FineWeb, digit pairs)
    priority_subwords = ["'s", "'t", "'re", "'ve", "'m", "'ll", "'d", "//", "://", "eW", "40", "409", "14", "141"]
    merges: list[str] = []
    seen_merges: set[tuple[str, str]] = set()
    next_id = 256

    def _add_merge(a: str, b: str) -> str:
        nonlocal next_id
        merged = a + b
        if (a, b) not in seen_merges and a in vocab and b in vocab and merged not in vocab:
            seen_merges.add((a, b))
            vocab[merged] = next_id
            next_id += 1
            merges.append(f"{a} {b}")
        return merged

    for sw in priority_subwords:
        pieces = [b2u[c] for c in sw.encode("utf-8")]
        cur = pieces[0]
        for nxt in pieces[1:]:
            cur = _add_merge(cur, nxt)

    # Build character-by-character merges for all base words (both bare and space-prefixed)
    for prefix in ("", sp):
        for w in base_words:
            pieces = [b2u[c] for c in w.encode("utf-8")]
            if prefix:
                pieces = [prefix] + pieces
            cur = pieces[0]
            for nxt in pieces[1:]:
                cur = _add_merge(cur, nxt)

    # Expand with realistic bigrams/suffixes up to `num_merges`
    rng = random.Random(20261211)
    ascii_pool = [b2u[c] for c in b"etaoinshrdlcumwfgypbvkjxqz0123456789_ .,:;()[]{}\n"]
    # Add common 2-char pairs first
    for a in ascii_pool[:32]:
        for b in ascii_pool[:32]:
            if len(merges) >= num_merges:
                break
            _add_merge(a, b)
        if len(merges) >= num_merges:
            break

    # Add synthetic hierarchical merges up to num_merges to stress hash table build & lookup
    existing_keys = list(vocab.keys())
    while len(merges) < num_merges:
        a = existing_keys[rng.randrange(len(existing_keys))]
        b = ascii_pool[rng.randrange(len(ascii_pool))]
        if len(a) + len(b) <= 16:
            m_tok = _add_merge(a, b)
            if m_tok not in existing_keys and m_tok in vocab:
                existing_keys.append(m_tok)

    eos_id = next_id
    vocab["<|endoftext|>"] = eos_id
    tok_json = {
        "version": "1.0",
        "truncation": None,
        "padding": None,
        "added_tokens": [
            {
                "id": eos_id,
                "content": "<|endoftext|>",
                "single_word": False,
                "lstrip": False,
                "rstrip": False,
                "normalized": False,
                "special": True,
            }
        ],
        "normalizer": None,
        "pre_tokenizer": {
            "type": "Sequence",
            "pretokenizers": [
                {
                    "type": "Split",
                    "pattern": {
                        "Regex": PRETOK_REGEXES[pretok_mode],
                    },
                    "behavior": "Isolated",
                    "invert": False,
                },
                {
                    "type": "ByteLevel",
                    "add_prefix_space": False,
                    "trim_offsets": False,
                    "use_regex": False,
                },
            ],
        },
        "post_processor": None,
        "decoder": {"type": "ByteLevel", "add_prefix_space": False, "trim_offsets": False, "use_regex": False},
        "model": {
            "type": "BPE",
            "dropout": None,
            "unk_token": None,
            "continuing_subword_prefix": "",
            "end_of_word_suffix": "",
            "fuse_unk": False,
            "byte_fallback": False,
            "vocab": vocab,
            "merges": merges,
        },
    }
    out_path.write_text(json.dumps(tok_json), encoding="utf-8")
    return out_path


def build_deterministic_corpus(num_rows: int = 4000) -> tuple[bytes, list[int]]:
    """Build a deterministic 4,000-row mixed corpus (English prose, C/Python code, UTF-8 accents, long >4096-tok docs, ties)."""
    rng = random.Random(42)
    sentences = [
        "The transformer attention mechanism computes scaled dot products across sequence positions for every layer. ",
        "In C99 systems engineering, cache line alignment and lock-free worker queues avoid false sharing across 16 threads. ",
        "def pack_bfd(lengths, seq_len=4096): return [sorted(bins) for bins in lengths if bins] # deterministic tie-break\n",
        "Educational datasets like FineWeb-Edu mix prose, formulas (E = mc^2, 3.14159), tables, and structured markup. ",
        "Café résumé naïve über München — UTF-8 multi-byte codepoints test the Unicode LUT pre-tokenizer fast path! ",
        "struct hbpe_worker_scratch_t { uint32_t offset; int64_t total_tokens; int32_t pair_rank; };\n",
    ]
    buf = bytearray()
    offsets = [0]
    for i in range(num_rows):
        if i % 97 == 0:
            # Very short / tie-heavy document
            s = sentences[i % len(sentences)][:24]
        elif i % 41 == 0:
            # Long document exceeding 4096 tokens to exercise truncation path!
            s = "".join(sentences[(i + k) % len(sentences)] for k in range(320))
        else:
            reps = rng.randint(4, 38)
            s = "".join(sentences[rng.randrange(len(sentences))] for _ in range(reps))
        b = s.encode("utf-8")
        buf.extend(b)
        offsets.append(len(buf))
    return bytes(buf), offsets


def run_single_worktree_pass(
    wt_root: Path,
    tok_json_path: Path,
    corpus_bytes: bytes,
    corpus_offsets: list[int],
    *,
    compiler: str,
    num_threads: int = 16,
    seq_length: int = 4096,
    batch_size: int = 1000,
    eos_id: int = 16640,
    snappy_pages: list[tuple[bytes, int]] | None = None,
    snappy_expected_sha: str | None = None,
) -> dict[str, Any]:
    """Run one complete cold-compile + load + Snappy + tokenize + BFD-pack pass and capture timings + exact SHA-256 digests."""
    if snappy_pages is None or snappy_expected_sha is None:
        snappy_pages, snappy_expected_sha, _ = build_snappy_test_pages()

    compile_profile: dict[str, Any] = {}
    lib, tmpdir, compile_ms, tu_count = compile_and_load_native_bpe(
        wt_root,
        compiler=compiler,
        werror=True,
        profile_out=compile_profile,
    )
    try:
        err_buf = ctypes.create_string_buffer(512)
        t_load0 = time.perf_counter()
        tok_ptr = lib.hbpe_load_tokenizer(str(tok_json_path).encode("utf-8"), num_threads, err_buf, 512)
        load_ms = (time.perf_counter() - t_load0) * 1000.0
        if not tok_ptr:
            raise RuntimeError(f"hbpe_load_tokenizer failed: {err_buf.value.decode('utf-8', 'ignore')}")

        # Pre-allocate ctypes buffers for realistic 64 KiB Parquet-sized Snappy page decompression
        c_snappy_inputs = [
            ((ctypes.c_uint8 * len(comp)).from_buffer_copy(comp), len(comp), raw_len)
            for comp, raw_len in snappy_pages
        ]
        snappy_total_bytes = sum(raw_len for _, raw_len in snappy_pages)
        c_snappy_out = (ctypes.c_uint8 * max(1, snappy_total_bytes))()
        snappy_out_base = ctypes.addressof(c_snappy_out)

        t_snap0 = time.perf_counter()
        snappy_off = 0
        for c_in, c_in_len, raw_len in c_snappy_inputs:
            ok_snap = lib.hbpe_snappy_decompress(ctypes.byref(c_in), c_in_len, snappy_out_base + snappy_off, raw_len)
            if ok_snap != 1:
                raise RuntimeError(f"hbpe_snappy_decompress returned {ok_snap} at offset {snappy_off}")
            snappy_off += raw_len
        snappy_ms = (time.perf_counter() - t_snap0) * 1000.0
        snappy_out_sha = hashlib.sha256(ctypes.string_at(c_snappy_out, snappy_total_bytes)).hexdigest()[:16]
        snappy_ok = snappy_out_sha == snappy_expected_sha

        num_rows = len(corpus_offsets) - 1
        c_data = (ctypes.c_uint8 * len(corpus_bytes)).from_buffer_copy(corpus_bytes)
        c_offs = (ctypes.c_int64 * len(corpus_offsets))(*corpus_offsets)

        try:
            t_tok0 = time.perf_counter()
            tok_res_p = lib.hbpe_tokenize_batch(
                tok_ptr,
                None,  # validity bitmap (all valid)
                ctypes.byref(c_offs),
                ctypes.byref(c_data),
                0,  # arr_offset
                num_rows,
                1,  # is_large_str=1 (int64 offsets)
                seq_length,
                eos_id,
                1,  # bfd_truncate=1
                num_threads,
                1,  # drop_rejected_when_no_fallback=1
            )
            tok_ms = (time.perf_counter() - t_tok0) * 1000.0
            if not tok_res_p:
                raise RuntimeError("hbpe_tokenize_batch returned NULL")
            tr = tok_res_p.contents
            if tr.err != 0:
                raise RuntimeError(f"hbpe_tokenize_batch error code {tr.err}")

            n_out = int(tr.num_out_rows)
            tot_toks = int(tr.total_tokens)
            ids_bytes = ctypes.string_at(tr.flat_ids, tot_toks * 4) if tot_toks > 0 else b""
            off_ptr = tr.flat_offsets64 if tr.large_offsets else tr.flat_offsets32
            off_elem = 8 if tr.large_offsets else 4
            off_bytes = ctypes.string_at(off_ptr, (n_out + 1) * off_elem) if n_out >= 0 else b""
            tok_ids_sha = hashlib.sha256(ids_bytes).hexdigest()[:16]
            tok_off_sha = hashlib.sha256(off_bytes).hexdigest()[:16]

            # Now run hbpe_pack_bfd on the real tokenized output!
            t_bfd0 = time.perf_counter()
            pack_res_p = lib.hbpe_pack_bfd(
                off_ptr,
                tr.flat_ids,
                0,
                n_out,
                seq_length,
                batch_size,
                int(tr.large_offsets),
                4,  # int32 token IDs
                num_threads,
            )
            bfd_ms = (time.perf_counter() - t_bfd0) * 1000.0
            if not pack_res_p:
                raise RuntimeError("hbpe_pack_bfd returned NULL")
            pr = pack_res_p.contents
            if pr.err != 0:
                raise RuntimeError(f"hbpe_pack_bfd error code {pr.err}")

            p_tot = int(pr.total_tokens)
            p_pieces = int(pr.total_pieces)
            p_bins = int(pr.num_bins)
            p_ids_bytes = ctypes.string_at(pr.flat_ids, p_tot * 4) if p_tot > 0 else b""
            p_lens_bytes = ctypes.string_at(pr.flat_seq_lengths, p_pieces * 4) if p_pieces > 0 else b""
            bfd_ids_sha = hashlib.sha256(p_ids_bytes).hexdigest()[:16]
            bfd_lens_sha = hashlib.sha256(p_lens_bytes).hexdigest()[:16]

            out = {
                "tu_count": tu_count,
                "tu_compile_ms": compile_profile["tu_compile_ms"],
                "tu_opt_flags": compile_profile["tu_opt_flags"],
                "link_ms": compile_profile["link_ms"],
                "dlopen_lut_ms": compile_profile["dlopen_lut_ms"],
                "critical_path_tu": compile_profile["critical_path_tu"],
                "cold_compile_ms": round(compile_ms, 3),
                "load_tokenizer_ms": round(load_ms, 3),
                "snappy_ms": round(snappy_ms, 3),
                "tokenize_batch_ms": round(tok_ms, 3),
                "pack_bfd_ms": round(bfd_ms, 3),
                "total_ms": round(compile_ms + load_ms + snappy_ms + tok_ms + bfd_ms, 3),
                "digests": {
                    "snappy_pages": len(snappy_pages),
                    "snappy_bytes": snappy_total_bytes,
                    "snappy_ok": snappy_ok,
                    "snappy_out_sha256": snappy_out_sha,
                    "num_out_rows": n_out,
                    "total_tokens": tot_toks,
                    "num_fallback": int(tr.num_fallback),
                    "num_rejected": int(tr.num_rejected),
                    "tok_ids_sha256": tok_ids_sha,
                    "tok_offsets_sha256": tok_off_sha,
                    "bfd_num_bins": p_bins,
                    "bfd_total_tokens": p_tot,
                    "bfd_total_pieces": p_pieces,
                    "bfd_ids_sha256": bfd_ids_sha,
                    "bfd_seq_lens_sha256": bfd_lens_sha,
                },
            }
            lib.hbpe_free_pack_result(pack_res_p, 1)
            lib.hbpe_free_tok_result(tok_res_p, 1)
            return out
        finally:
            lib.hbpe_free_tokenizer(tok_ptr)
    finally:
        tmpdir.cleanup()


def run_paired_cpu16_t0(
    base_wt: Path,
    cand_wt: Path | None,
    *,
    repeats: int = 5,
    num_rows: int = 4000,
    num_threads: int = 16,
    pretok_mode: str = "o200k",
) -> dict[str, Any]:
    """Run paired interleaved (AB / BA alternating) T0 benchmark and exact digest verification."""
    if pretok_mode not in PRETOK_REGEXES:
        raise ValueError(f"Unsupported pretok_mode={pretok_mode!r}; expected one of {sorted(PRETOK_REGEXES)}")
    compiler = _find_compiler()
    snappy_pages, snappy_expected_sha, _ = build_snappy_test_pages()
    with tempfile.TemporaryDirectory(prefix="ar_cpu16_data_") as td:
        tok_path = build_synthetic_bpe_tokenizer_json(
            Path(td) / "tokenizer.json",
            num_merges=16384,
            pretok_mode=pretok_mode,
        )
        eos_id = json.loads(tok_path.read_text(encoding="utf-8"))["added_tokens"][0]["id"]
        corpus_bytes, corpus_offsets = build_deterministic_corpus(num_rows=num_rows)

        pass_kw = {
            "compiler": compiler,
            "num_threads": num_threads,
            "eos_id": eos_id,
            "snappy_pages": snappy_pages,
            "snappy_expected_sha": snappy_expected_sha,
        }

        # Warm-up filesystem cache once (not timed)
        _ = run_single_worktree_pass(base_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw)
        if cand_wt is not None:
            _ = run_single_worktree_pass(cand_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw)

        base_runs: list[dict[str, Any]] = []
        cand_runs: list[dict[str, Any]] = []
        for i in range(repeats):
            if cand_wt is None:
                base_runs.append(run_single_worktree_pass(base_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw))
            elif i % 2 == 0:
                base_runs.append(run_single_worktree_pass(base_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw))
                cand_runs.append(run_single_worktree_pass(cand_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw))
            else:
                cand_runs.append(run_single_worktree_pass(cand_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw))
                base_runs.append(run_single_worktree_pass(base_wt, tok_path, corpus_bytes, corpus_offsets, **pass_kw))

    stages = ("cold_compile_ms", "load_tokenizer_ms", "snappy_ms", "tokenize_batch_ms", "pack_bfd_ms", "total_ms")
    base_medians = {s: round(st.median([r[s] for r in base_runs]), 3) for s in stages}
    tot_med = max(base_medians["total_ms"], 1e-6)
    stage_shares_pct = {
        s: round((base_medians[s] / tot_med) * 100.0, 2)
        for s in ("cold_compile_ms", "load_tokenizer_ms", "snappy_ms", "tokenize_batch_ms", "pack_bfd_ms")
    }
    base_tu_names = list(base_runs[0]["tu_compile_ms"].keys())
    base_tu_compile_ms = {
        tu: round(st.median([r["tu_compile_ms"][tu] for r in base_runs]), 3) for tu in base_tu_names
    }
    base_link_ms = round(st.median([r["link_ms"] for r in base_runs]), 3)
    base_dlopen_lut_ms = round(st.median([r["dlopen_lut_ms"] for r in base_runs]), 3)
    base_crit_tu = max(base_tu_compile_ms, key=lambda k: base_tu_compile_ms[k]) if base_tu_compile_ms else ""

    base_digest = base_runs[0]["digests"]
    base_deterministic = all(r["digests"] == base_digest for r in base_runs) and bool(base_digest.get("snappy_ok"))

    result: dict[str, Any] = {
        "compiler": compiler,
        "pretok_mode": pretok_mode,
        "repeats": repeats,
        "num_rows": num_rows,
        "num_threads": num_threads,
        "base_wt": str(base_wt),
        "base_medians_ms": base_medians,
        "base_stage_shares_pct": stage_shares_pct,
        "tu_compile_ms": base_tu_compile_ms,
        "tu_opt_flags": base_runs[0]["tu_opt_flags"],
        "link_ms": base_link_ms,
        "dlopen_lut_ms": base_dlopen_lut_ms,
        "critical_path_tu": base_crit_tu,
        "critical_path_tu_ms": base_tu_compile_ms.get(base_crit_tu, 0.0),
        "snappy_ms": base_medians["snappy_ms"],
        "base_deterministic": base_deterministic,
        "base_digests": base_digest,
    }
    if cand_wt is not None:
        cand_medians = {s: round(st.median([r[s] for r in cand_runs]), 3) for s in stages}
        cand_tu_names = list(cand_runs[0]["tu_compile_ms"].keys())
        cand_tu_compile_ms = {
            tu: round(st.median([r["tu_compile_ms"][tu] for r in cand_runs]), 3) for tu in cand_tu_names
        }
        cand_link_ms = round(st.median([r["link_ms"] for r in cand_runs]), 3)
        cand_crit_tu = max(cand_tu_compile_ms, key=lambda k: cand_tu_compile_ms[k]) if cand_tu_compile_ms else ""

        cand_digest = cand_runs[0]["digests"]
        cand_deterministic = all(r["digests"] == cand_digest for r in cand_runs) and bool(cand_digest.get("snappy_ok"))
        parity_ok = base_deterministic and cand_deterministic and (cand_digest == base_digest)
        paired_stages = (
            "cold_compile_ms",
            "link_ms",
            "load_tokenizer_ms",
            "snappy_ms",
            "tokenize_batch_ms",
            "pack_bfd_ms",
            "total_ms",
        )
        stage_paired = {
            s: paired_stats([r[s] for r in base_runs], [r[s] for r in cand_runs]) for s in paired_stages
        }
        common_tus = [tu for tu in base_tu_names if tu in cand_tu_compile_ms]
        paired_tu = {
            tu: paired_stats([r["tu_compile_ms"][tu] for r in base_runs], [r["tu_compile_ms"][tu] for r in cand_runs])
            for tu in common_tus
        }
        tot_speedup = round(base_medians["total_ms"] / max(cand_medians["total_ms"], 1e-6), 4)
        result.update(
            {
                "cand_wt": str(cand_wt),
                "cand_medians_ms": cand_medians,
                "cand_tu_compile_ms": cand_tu_compile_ms,
                "cand_link_ms": cand_link_ms,
                "cand_critical_path_tu": cand_crit_tu,
                "cand_critical_path_tu_ms": cand_tu_compile_ms.get(cand_crit_tu, 0.0),
                "cand_deterministic": cand_deterministic,
                "cand_digests": cand_digest,
                "parity_ok": parity_ok,
                "speedup": tot_speedup,
                "paired_by_stage": stage_paired,
                "paired_tu_compile_ms": paired_tu,
            }
        )
    else:
        result["parity_ok"] = base_deterministic
        result["speedup"] = 1.0
    return result


def main() -> None:
    p = argparse.ArgumentParser(description="Deterministic paired T0 harness for Halo CPU16 C99 native_bpe engine")
    p.add_argument("--base-wt", required=True, help="Path to baseline Halo worktree")
    p.add_argument("--cand-wt", default=None, help="Optional path to candidate Halo worktree for paired A/B")
    p.add_argument("--repeats", type=int, default=5)
    p.add_argument("--num-rows", type=int, default=4000)
    p.add_argument("--num-threads", type=int, default=16)
    p.add_argument("--pretok-mode", choices=("o200k", "cl100k", "mistral"), default="o200k")
    p.add_argument("--out-json", default=None)
    args = p.parse_args()

    res = run_paired_cpu16_t0(
        Path(args.base_wt),
        Path(args.cand_wt) if args.cand_wt else None,
        repeats=args.repeats,
        num_rows=args.num_rows,
        num_threads=args.num_threads,
        pretok_mode=args.pretok_mode,
    )
    txt = json.dumps(res, indent=2)
    if args.out_json:
        Path(args.out_json).parent.mkdir(parents=True, exist_ok=True)
        Path(args.out_json).write_text(txt, encoding="utf-8")
    print(txt)
    if not res.get("parity_ok"):
        sys.exit(2)


if __name__ == "__main__":
    main()
