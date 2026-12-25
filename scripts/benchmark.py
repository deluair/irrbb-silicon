#!/usr/bin/env python3
"""Interleaved multi-rep benchmark harness recording live CNTFRQ_EL0 per binary and full US sector ALM metrics.

Writes `data/benchmark_results.json` with binary SHA-256 receipts, per-binary CNTFRQ_EL0,
interleaved compute timings (median, p10, p90, min, max), speedups, and verified Q3 2026
US banking sector EVE / NII / Tier-1 outlier / behavioral sweep findings.
"""

from __future__ import annotations

import csv
import datetime as dt
import hashlib
import json
import pathlib
import platform
import subprocess
import sys
import tempfile
import time

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.oracle import compute_oracle, load_input, read_output

BIN_ARM64 = ROOT / "dist" / "irrbb_arm64"
BIN_SIMD = ROOT / "build" / "irrbb_c_simd"
BIN_SCALAR = ROOT / "build" / "irrbb_c_scalar"
INPUT_BIN = ROOT / "data" / "irrbb_input.bin"
FDIC_CSV = ROOT / "data" / "fdic_call_2026q3.csv"
GSW_JSON = ROOT / "data" / "fed_gsw_2026q3.json"
OUT_JSON = ROOT / "data" / "benchmark_results.json"

WARMUP_REPS = 5
MEASURED_REPS = 30
PYTHON_REPS = 10


def sha256_file(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_kv(stdout: str) -> dict[str, int]:
    out: dict[str, int] = {}
    for ln in stdout.splitlines():
        if "=" in ln:
            k, v = ln.split("=", 1)
            out[k.strip()] = int(v.strip())
    return out


def ticks_to_ns_safe(ticks: int, freq: int) -> int:
    q, r = divmod(ticks, freq)
    return q * 1_000_000_000 + (r * 1_000_000_000) // freq


def stats_ms(ns_list: list[int]) -> dict[str, float]:
    arr = np.array(ns_list, dtype=np.float64) / 1e6
    return {
        "median_ms": float(np.median(arr)),
        "mean_ms": float(np.mean(arr)),
        "p10_ms": float(np.percentile(arr, 10)),
        "p90_ms": float(np.percentile(arr, 90)),
        "min_ms": float(np.min(arr)),
        "max_ms": float(np.max(arr)),
    }


def main() -> None:
    cpu_brand = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    ncpu = int(subprocess.check_output(["sysctl", "-n", "hw.ncpu"], text=True).strip())
    mem_gb = int(subprocess.check_output(["sysctl", "-n", "hw.memsize"], text=True).strip()) / (1024**3)
    clang_ver = subprocess.check_output(["clang", "--version"], text=True).splitlines()[0].strip()

    # Disassembly stats
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insns = [ln for ln in dis.splitlines() if ln.startswith("0000000100")]
    neon_2d_cnt = sum(1 for ln in insns if ".2d" in ln)
    neon_16b_cnt = sum(1 for ln in insns if ".16b" in ln)

    bins = [
        ("arm64_neon", BIN_ARM64),
        ("c_neon_simd", BIN_SIMD),
        ("c_scalar", BIN_SCALAR),
    ]
    ns_samples: dict[str, list[int]] = {k: [] for k, _ in bins}
    tick_samples: dict[str, list[int]] = {k: [] for k, _ in bins}
    wall_ns_samples: dict[str, list[int]] = {k: [] for k, _ in bins}
    freqs: dict[str, int] = {}

    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        out_paths = {k: tdp / f"{k}.bin" for k, _ in bins}

        # Warmup interleaved
        for _ in range(WARMUP_REPS):
            for name, exe in bins:
                p = subprocess.run([str(exe), str(INPUT_BIN), str(out_paths[name])], capture_output=True, text=True, check=True)
                kv = parse_kv(p.stdout)
                freqs[name] = kv["CNTFRQ_HZ"]

        # Measured interleaved rounds (rotating order each round to cancel thermal/scheduling drift)
        for rep in range(MEASURED_REPS):
            rot = rep % len(bins)
            order = bins[rot:] + bins[:rot]
            for name, exe in order:
                w0 = time.perf_counter_ns()
                p = subprocess.run([str(exe), str(INPUT_BIN), str(out_paths[name])], capture_output=True, text=True, check=True)
                w1 = time.perf_counter_ns()
                kv = parse_kv(p.stdout)
                freq = kv["CNTFRQ_HZ"]
                ticks = kv["COMPUTE_TICKS"]
                ns = ticks_to_ns_safe(ticks, freq)
                assert ns == kv["COMPUTE_NS"], f"{name}: ns mismatch {ns} vs {kv['COMPUTE_NS']}"
                freqs[name] = freq
                tick_samples[name].append(ticks)
                ns_samples[name].append(ns)
                wall_ns_samples[name].append(w1 - w0)

        arm_res = read_output(out_paths["arm64_neon"])
        simd_res = read_output(out_paths["c_neon_simd"])
        scalar_res = read_output(out_paths["c_scalar"])

    # Python NumPy/SciPy oracle compute timings (in-process, pure compute only)
    inp = load_input(INPUT_BIN)
    py_ns: list[int] = []
    oracle_res = None
    for _ in range(2):
        compute_oracle(inp)
    for _ in range(PYTHON_REPS):
        oracle_res = compute_oracle(inp)
        py_ns.append(int(oracle_res["compute_ticks"]))
    assert oracle_res is not None

    # Compute exact accuracy receipts vs oracle
    def max_rel_vs_oracle(res: dict) -> float:
        n = oracle_res["n_banks"]
        m = 0.0
        for k in (
            "bank_base_eve", "bank_dur_a", "bank_dur_l", "bank_dur_gap",
            "bank_conv_a", "bank_conv_l", "bank_worst_deve",
            "bank_worst_pct_t1", "bank_max_abs_pct_t1", "bank_deve_basel", "bank_dnii_basel",
        ):
            ov = oracle_res[k][..., :n]
            gv = res[k][..., :n]
            m = max(m, float(np.max(np.abs(gv - ov) / np.maximum(np.abs(ov), 1.0))))
        return m

    arm_max_rel = max_rel_vs_oracle(arm_res)
    simd_max_rel = max_rel_vs_oracle(simd_res)
    scalar_max_rel = max_rel_vs_oracle(scalar_res)

    # Top US banks breakdown from FDIC CSV + arm64 output
    bank_meta: list[dict] = []
    with FDIC_CSV.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            asset_k = float(row["ASSET"] or 0)
            t1_k = float(row["RBCT1J"] or 0)
            if asset_k <= 0 or t1_k <= 0:
                continue
            bank_meta.append(
                {
                    "cert": int(row["CERT"]),
                    "name": row["NAME"],
                    "state": row["STALP"],
                    "asset_usd_m": asset_k / 1000.0,
                    "t1_usd_m": t1_k / 1000.0,
                }
            )
    assert len(bank_meta) == arm_res["n_banks"]

    top_idx = sorted(range(len(bank_meta)), key=lambda i: bank_meta[i]["asset_usd_m"], reverse=True)[:10]
    top_banks = []
    for i in top_idx:
        m = bank_meta[i]
        top_banks.append(
            {
                "cert": m["cert"],
                "name": m["name"],
                "state": m["state"],
                "asset_usd_b": round(m["asset_usd_m"] / 1e3, 2),
                "t1_usd_b": round(m["t1_usd_m"] / 1e3, 2),
                "dur_a_yr": round(float(arm_res["bank_dur_a"][i]), 2),
                "dur_l_yr": round(float(arm_res["bank_dur_l"][i]), 2),
                "dur_gap_yr": round(float(arm_res["bank_dur_gap"][i]), 2),
                "par_up_deve_usd_b": round(float(arm_res["bank_deve_basel"][0, i]) / 1e3, 2),
                "steepener_deve_usd_b": round(float(arm_res["bank_deve_basel"][2, i]) / 1e3, 2),
                "worst_deve_pct_t1": round(100.0 * float(arm_res["bank_worst_pct_t1"][i]), 2),
                "par_up_dnii_usd_b": round(float(arm_res["bank_dnii_basel"][0, i]) / 1e3, 2),
            }
        )

    n = arm_res["n_banks"]
    basel_names = [
        "Parallel Up (+200 bp)",
        "Parallel Down (-200 bp)",
        "Steepener (-195 / +202.5 bp)",
        "Flattener (+240 / -135 bp)",
        "Short Up (+300 bp)",
        "Short Down (-300 bp)",
    ]
    basel_scenarios = []
    for s in range(6):
        basel_scenarios.append(
            {
                "index": s,
                "name": basel_names[s],
                "sys_deve_usd_b": round(float(arm_res["sys_scen_deve"][s]) / 1e3, 2),
                "sys_deve_pct_t1": round(100.0 * float(arm_res["sys_scen_deve"][s]) / arm_res["sys_total_t1"], 2),
                "outlier_count": int(arm_res["sys_scen_outliers"][s]),
                "outlier_pct_banks": round(100.0 * int(arm_res["sys_scen_outliers"][s]) / n, 2),
                "sys_dnii_usd_b": round(float(arm_res["sys_basel_dnii"][s]) / 1e3, 2),
            }
        )

    # Parallel stress curve (-300..+420 bp, indices 6..30 in sys_scen_deve)
    parallel_grid = []
    for m_idx in range(25):
        bp = -300 + 30 * m_idx
        s = 6 + m_idx
        parallel_grid.append(
            {
                "shock_bp": bp,
                "sys_deve_usd_b": round(float(arm_res["sys_scen_deve"][s]) / 1e3, 2),
                "sys_deve_pct_t1": round(100.0 * float(arm_res["sys_scen_deve"][s]) / arm_res["sys_total_t1"], 2),
                "outlier_count": int(arm_res["sys_scen_outliers"][s]),
            }
        )

    # 5x5 behavioral sweep matrix
    tau_grid = [float(x) for x in inp["tau_grid"]]
    beta_grid = [float(x) for x in inp["beta_grid"]]
    sweep_cells = []
    for ti, tau in enumerate(tau_grid):
        for bi, beta in enumerate(beta_grid):
            idx = ti * 5 + bi
            sweep_cells.append(
                {
                    "tau_yr": tau,
                    "beta": beta,
                    "sys_worst_deve_usd_b": round(float(arm_res["sweep_deve_sum"][idx]) / 1e3, 2),
                    "sys_worst_deve_pct_t1": round(
                        100.0 * float(arm_res["sweep_deve_sum"][idx]) / arm_res["sys_total_t1"], 2
                    ),
                    "outlier_count": int(arm_res["sweep_outlier_cnt"][idx]),
                    "outlier_pct_banks": round(100.0 * int(arm_res["sweep_outlier_cnt"][idx]) / n, 2),
                    "outlier_asset_pct": round(
                        100.0 * float(arm_res["sweep_outlier_assets"][idx]) / arm_res["sys_total_assets"], 2
                    ),
                    "par_up_dnii_usd_b": round(float(arm_res["sweep_par_up_dnii"][idx]) / 1e3, 2),
                    "par_dn_dnii_usd_b": round(float(arm_res["sweep_par_dn_dnii"][idx]) / 1e3, 2),
                }
            )

    arm_st = stats_ms(ns_samples["arm64_neon"])
    simd_st = stats_ms(ns_samples["c_neon_simd"])
    scalar_st = stats_ms(ns_samples["c_scalar"])
    py_st = stats_ms(py_ns)

    # Total bank-scenario valuations per execution:
    # 6 Basel + 50 stress + 25*(6 Basel behavioral) = 206 scenarios * n_banks
    total_valuations = (6 + 50 + 25 * 6) * n
    arm_vals_per_sec = total_valuations / (arm_st["median_ms"] / 1e3)

    gsw_curve = json.loads(GSW_JSON.read_text(encoding="utf-8"))

    result = {
        "generated_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "machine": {
            "cpu": cpu_brand,
            "arch": platform.machine(),
            "ncpu": ncpu,
            "ram_gb": round(mem_gb, 1),
            "os": f"macOS {platform.mac_ver()[0]}",
            "clang": clang_ver,
        },
        "binary_receipts": {
            "arm64_neon": {
                "path": "dist/irrbb_arm64",
                "bytes": BIN_ARM64.stat().st_size,
                "sha256": sha256_file(BIN_ARM64),
                "instruction_count": len(insns),
                "neon_2d_count": neon_2d_cnt,
                "neon_16b_count": neon_16b_cnt,
                "cntfrq_hz": freqs["arm64_neon"],
                "max_rel_err_vs_oracle": arm_max_rel,
            },
            "c_neon_simd": {
                "path": "build/irrbb_c_simd",
                "cflags": "-O3 -mcpu=native -Wall -Wextra -Werror",
                "bytes": BIN_SIMD.stat().st_size,
                "sha256": sha256_file(BIN_SIMD),
                "cntfrq_hz": freqs["c_neon_simd"],
                "max_rel_err_vs_oracle": simd_max_rel,
            },
            "c_scalar": {
                "path": "build/irrbb_c_scalar",
                "cflags": "-O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror",
                "bytes": BIN_SCALAR.stat().st_size,
                "sha256": sha256_file(BIN_SCALAR),
                "cntfrq_hz": freqs["c_scalar"],
                "max_rel_err_vs_oracle": scalar_max_rel,
            },
            "input_bin": {
                "path": "data/irrbb_input.bin",
                "bytes": INPUT_BIN.stat().st_size,
                "sha256": sha256_file(INPUT_BIN),
            },
        },
        "benchmark": {
            "warmup_reps": WARMUP_REPS,
            "measured_reps": MEASURED_REPS,
            "python_reps": PYTHON_REPS,
            "n_banks": n,
            "total_valuations_per_run": total_valuations,
            "arm64_neon_compute": arm_st,
            "arm64_neon_wall": stats_ms(wall_ns_samples["arm64_neon"]),
            "c_neon_simd_compute": simd_st,
            "c_neon_simd_wall": stats_ms(wall_ns_samples["c_neon_simd"]),
            "c_scalar_compute": scalar_st,
            "c_scalar_wall": stats_ms(wall_ns_samples["c_scalar"]),
            "python_oracle_compute": py_st,
            "speedup_arm64_vs_scalar_c": round(scalar_st["median_ms"] / arm_st["median_ms"], 2),
            "speedup_arm64_vs_neon_c": round(simd_st["median_ms"] / arm_st["median_ms"], 2),
            "speedup_arm64_vs_python": round(py_st["median_ms"] / arm_st["median_ms"], 2),
            "arm64_valuations_per_sec": round(arm_vals_per_sec, 1),
        },
        "sector_summary": {
            "fdic_repdte": "20260930",
            "gsw_curve_date": gsw_curve["curve_date"],
            "gsw_1y_pct": round(gsw_curve["SVENY01_pct"], 2),
            "gsw_2y_pct": round(gsw_curve["SVENY02_pct"], 2),
            "gsw_5y_pct": round(gsw_curve["SVENY05_pct"], 2),
            "gsw_10y_pct": round(gsw_curve["SVENY10_pct"], 2),
            "gsw_20y_pct": round(gsw_curve["SVENY20_pct"], 2),
            "n_banks": n,
            "total_assets_usd_t": round(arm_res["sys_total_assets"] / 1e6, 2),
            "total_t1_usd_t": round(arm_res["sys_total_t1"] / 1e6, 2),
            "base_eve_usd_b": round(arm_res["sys_base_eve"] / 1e3, 2),
            "worst_deve_sum_usd_b": round(arm_res["sys_worst_deve_sum"] / 1e3, 2),
            "worst_deve_pct_t1": round(100.0 * arm_res["sys_worst_deve_sum"] / arm_res["sys_total_t1"], 2),
            "outlier_adverse_count": int(arm_res["outlier_adverse_count"]),
            "outlier_adverse_pct_banks": round(100.0 * arm_res["outlier_adverse_count"] / n, 2),
            "outlier_abs_count": int(arm_res["outlier_abs_count"]),
            "outlier_abs_pct_banks": round(100.0 * arm_res["outlier_abs_count"] / n, 2),
            "outlier_assets_usd_t": round(arm_res["sys_outlier_assets"] / 1e6, 2),
            "outlier_assets_pct_sector": round(
                100.0 * arm_res["sys_outlier_assets"] / arm_res["sys_total_assets"], 2
            ),
            "median_dur_a_yr": round(float(np.median(arm_res["bank_dur_a"][:n])), 2),
            "median_dur_l_yr": round(float(np.median(arm_res["bank_dur_l"][:n])), 2),
            "median_dur_gap_yr": round(float(np.median(arm_res["bank_dur_gap"][:n])), 2),
            "median_worst_deve_pct_t1": round(100.0 * float(np.median(arm_res["bank_worst_pct_t1"][:n])), 2),
            "p10_worst_deve_pct_t1": round(100.0 * float(np.percentile(arm_res["bank_worst_pct_t1"][:n], 10)), 2),
        },
        "basel_2026_scenarios": basel_scenarios,
        "parallel_stress_grid": parallel_grid,
        "behavioral_sweep": {
            "tau_grid_yr": tau_grid,
            "beta_grid": beta_grid,
            "cells": sweep_cells,
        },
        "top_10_us_banks": top_banks,
    }

    OUT_JSON.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    b = result["benchmark"]
    s = result["sector_summary"]
    print(f"[bench] Wrote {OUT_JSON}")
    print(
        f"  ARM64+NEON : {b['arm64_neon_compute']['median_ms']:.3f} ms "
        f"(p10={b['arm64_neon_compute']['p10_ms']:.3f}, p90={b['arm64_neon_compute']['p90_ms']:.3f}) "
        f"| {b['arm64_valuations_per_sec']/1e6:.2f}M bank-scenarios/s"
    )
    print(
        f"  NEON-C (-O3 -mcpu=native): {b['c_neon_simd_compute']['median_ms']:.3f} ms "
        f"(ARM64 vs NEON-C = {b['speedup_arm64_vs_neon_c']:.2f}x)"
    )
    print(
        f"  Scalar-C (-O3 -mcpu=native -fno-vec): {b['c_scalar_compute']['median_ms']:.3f} ms "
        f"(ARM64 vs Scalar-C = {b['speedup_arm64_vs_scalar_c']:.2f}x)"
    )
    print(
        f"  Python/NumPy: {b['python_oracle_compute']['median_ms']:.3f} ms "
        f"(ARM64 vs Python = {b['speedup_arm64_vs_python']:.2f}x)"
    )
    print(
        f"  Sector Q3 2026: {s['n_banks']} banks, ${s['total_assets_usd_t']}T assets, "
        f"${s['total_t1_usd_t']}T Tier 1, worst dEVE={s['worst_deve_sum_usd_b']:+.2f}B "
        f"({s['worst_deve_pct_t1']:+.2f}% T1), outliers={s['outlier_adverse_count']} ({s['outlier_adverse_pct_banks']}%)"
    )


if __name__ == "__main__":
    main()
