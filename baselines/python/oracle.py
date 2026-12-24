#!/usr/bin/env python3
"""Independent NumPy/SciPy reference oracle for US Banking Sector Basel SRP31 (2026) IRRBB ALM.

Reads `irrbb_input.bin`, evaluates exact 2026 Basel SRP31 6-scenario shocked discount curves,
50-scenario custom stress grid, bank-by-bank EVE / Duration / Convexity / 12m NII / Tier-1
outlier tests, and the 5x5 behavioral (tau_NMD, deposit_beta) sweep, and writes `output.bin`
in the exact binary format shared with the raw ARM64+NEON kernel and C baselines.
"""

from __future__ import annotations

import pathlib
import struct
import sys
import time

import numpy as np
from scipy.special import expm1

INPUT_HEADER_FMT = "<4sIIIIIIIdddddddddd16s"
INPUT_HEADER_SIZE = 128
PARAM_TABLE_END = 1152
OUTPUT_HEADER_FMT = "<4sIIIIIIIIIQQddddddd16s"
OUTPUT_HEADER_SIZE = 128
OUTPUT_BANK_OFFSET = 1760


def phi_exact(x: np.ndarray | float) -> np.ndarray:
    """Compute phi(x) = (1 - exp(-x)) / x stably for all x including x -> 0 using scipy.special.expm1."""
    xa = np.asarray(x, dtype=np.float64)
    out = np.empty_like(xa, dtype=np.float64)
    small = np.abs(xa) < 1e-7
    xs = xa[small]
    out[small] = 1.0 - 0.5 * xs + (xs * xs) / 6.0 - (xs * xs * xs) / 24.0
    xl = xa[~small]
    out[~small] = -expm1(-xl) / xl
    return out


def convexity_factor(r0: np.ndarray | float, t: np.ndarray | float) -> np.ndarray:
    """Exact continuous par-bond convexity C(r0, t) = 2 * (1 - (1 + r0*t)*exp(-r0*t)) / r0^2."""
    r0a = np.asarray(r0, dtype=np.float64)
    ta = np.asarray(t, dtype=np.float64)
    x = r0a * ta
    out = np.empty_like(x, dtype=np.float64)
    small = np.abs(x) < 1e-5
    xs = x[small]
    ts = ta[small] if ta.ndim > 0 else ta
    # 2 * (x^2/2 - x^3/3 + x^4/8 - x^5/30) / r0^2 = t^2 * (1 - 2x/3 + x^2/4 - x^3/15)
    out[small] = (ts * ts) * (1.0 - (2.0 / 3.0) * xs + 0.25 * xs * xs - (1.0 / 15.0) * xs * xs * xs)
    xl = x[~small]
    tl = ta[~small] if ta.ndim > 0 else ta
    # 2 * t^2 * (1 - (1 + x)*exp(-x)) / x^2
    num = -expm1(-xl) - xl * np.exp(-xl)
    out[~small] = 2.0 * (tl * tl) * num / (xl * xl)
    return out


def load_input(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    if len(raw) < PARAM_TABLE_END:
        raise ValueError(f"Input too small: {len(raw)} bytes")
    hdr = struct.unpack_from(INPUT_HEADER_FMT, raw, 0)
    magic, version, n_banks, n_pad, n_stress, n_tau, n_beta, _flags = hdr[:8]
    if magic != b"IRRB" or version != 1:
        raise ValueError(f"Bad header magic/version: {magic!r}/{version}")
    if n_banks == 0 or n_pad != ((n_banks + 1) & ~1) or n_stress != 50 or n_tau != 5 or n_beta != 5:
        raise ValueError("Invalid header dimensions")
    expected_bytes = PARAM_TABLE_END + 16 * n_pad * 8
    if len(raw) != expected_bytes:
        raise ValueError(f"Size mismatch: {len(raw)} != {expected_bytes}")

    (
        r_parallel,
        r_short,
        r_long,
        rate_floor,
        base_tau,
        base_beta,
        outlier_thresh,
        r0_overnight,
        r0_base_tau,
        _nmd_nib_pt,
    ) = hdr[8:18]

    off = INPUT_HEADER_SIZE
    t_contract = np.frombuffer(raw, dtype="<f8", count=6, offset=off).copy()
    off += 48
    r0_contract = np.frombuffer(raw, dtype="<f8", count=6, offset=off).copy()
    off += 48
    stress_dshort = np.frombuffer(raw, dtype="<f8", count=50, offset=off).copy()
    off += 400
    stress_dlong = np.frombuffer(raw, dtype="<f8", count=50, offset=off).copy()
    off += 400
    tau_grid = np.frombuffer(raw, dtype="<f8", count=5, offset=off).copy()
    off += 40
    r0_tau_grid = np.frombuffer(raw, dtype="<f8", count=5, offset=off).copy()
    off += 40
    beta_grid = np.frombuffer(raw, dtype="<f8", count=5, offset=off).copy()
    off += 48  # 40 + 8 pad
    assert off == PARAM_TABLE_END

    arrays = np.frombuffer(raw, dtype="<f8", count=16 * n_pad, offset=off).reshape(16, n_pad).copy()
    if not (
        np.all(np.isfinite(t_contract))
        and np.all(np.isfinite(r0_contract))
        and np.all(np.isfinite(stress_dshort))
        and np.all(np.isfinite(stress_dlong))
        and np.all(np.isfinite(tau_grid))
        and np.all(np.isfinite(r0_tau_grid))
        and np.all(np.isfinite(beta_grid))
        and np.all(np.isfinite(arrays))
    ):
        raise ValueError("Non-finite value in input")

    return {
        "n_banks": n_banks,
        "n_pad": n_pad,
        "r_parallel": r_parallel,
        "r_short": r_short,
        "r_long": r_long,
        "rate_floor": rate_floor,
        "base_tau": base_tau,
        "base_beta": base_beta,
        "outlier_thresh": outlier_thresh,
        "r0_overnight": r0_overnight,
        "r0_base_tau": r0_base_tau,
        "t_contract": t_contract,
        "r0_contract": r0_contract,
        "stress_dshort": stress_dshort,
        "stress_dlong": stress_dlong,
        "tau_grid": tau_grid,
        "r0_tau_grid": r0_tau_grid,
        "beta_grid": beta_grid,
        "A": arrays[0:6],
        "L": arrays[6:12],
        "D_nib": arrays[12],
        "D_ib": arrays[13],
        "T1": arrays[14],
        "ASSET": arrays[15],
    }


def basel_shock_scalars(t: np.ndarray, r_par: float, r_short: float, r_long: float) -> np.ndarray:
    """Return shape (6, len(t)) Basel SRP31 raw shocks dR_s(t) for scenarios 0..5.

    Scenario order:
      0: Parallel Up    (+r_par)
      1: Parallel Down  (-r_par)
      2: Steepener      (-0.65*r_short*S_short + 0.90*r_long*S_long)
      3: Flattener      (+0.80*r_short*S_short - 0.60*r_long*S_long)
      4: Short Up       (+r_short*S_short)
      5: Short Down     (-r_short*S_short)
    """
    s_short = np.exp(-t / 4.0)
    s_long = 1.0 - s_short
    out = np.empty((6, len(t)), dtype=np.float64)
    out[0] = r_par
    out[1] = -r_par
    out[2] = -0.65 * r_short * s_short + 0.90 * r_long * s_long
    out[3] = 0.80 * r_short * s_short - 0.60 * r_long * s_long
    out[4] = r_short * s_short
    out[5] = -r_short * s_short
    return out


def compute_oracle(inp: dict) -> dict:
    t0_ns = time.perf_counter_ns()
    n = inp["n_banks"]
    n_pad = inp["n_pad"]
    r_par = inp["r_parallel"]
    r_short = inp["r_short"]
    r_long = inp["r_long"]
    r_floor = inp["rate_floor"]
    base_tau = inp["base_tau"]
    base_beta = inp["base_beta"]
    thresh = inp["outlier_thresh"]
    r0_on = inp["r0_overnight"]
    r0_btau = inp["r0_base_tau"]
    tc = inp["t_contract"]
    r0c = inp["r0_contract"]

    A = inp["A"]  # (6, n_pad)
    L = inp["L"]  # (6, n_pad)
    G = A - L  # (6, n_pad) contractual gap
    D_nib = inp["D_nib"]
    D_ib = inp["D_ib"]
    T1 = inp["T1"]
    ASSET = inp["ASSET"]

    # 1. Build 56-scenario shocked rates at contractual buckets (6 Basel + 50 stress) and at base_tau
    all_t = np.concatenate([tc, np.array([base_tau, 0.0])])  # len 8: 0..5 contract, 6=base_tau, 7=overnight
    all_r0 = np.concatenate([r0c, np.array([r0_btau, r0_on])])

    dr_raw = np.empty((56, 8), dtype=np.float64)
    dr_raw[0:6] = basel_shock_scalars(all_t, r_par, r_short, r_long)
    s_short_all = np.exp(-all_t / 4.0)
    s_long_all = 1.0 - s_short_all
    dr_raw[6:56] = (
        inp["stress_dshort"][:, None] * s_short_all[None, :]
        + inp["stress_dlong"][:, None] * s_long_all[None, :]
    )

    r_shock = np.maximum(r_floor, all_r0[None, :] + dr_raw)
    dr_eff = r_shock - all_r0[None, :]  # (56, 8)

    # Price deltas dp_{s,k} = -(r_s - r_0) * t_k * phi(r_s * t_k) for contractual k=0..5
    dp_contract = -dr_eff[:, 0:6] * tc[None, :] * phi_exact(r_shock[:, 0:6] * tc[None, :])  # (56, 6)

    # NMD price deltas at baseline (base_tau, base_beta):
    # NIB (zero-coupon): dEVE_nib = -D_nib * (exp(-r_s*tau) - exp(-r_0*tau))
    e0_btau = float(np.exp(-r0_btau * base_tau))
    es_btau = np.exp(-r_shock[:, 6] * base_tau)
    dp_nib_base = -(es_btau - e0_btau)  # positive when rates rise (liability PV drops => EVE rises)

    # IB (par core fraction (1 - beta)): dEVE_ib = -(1 - beta) * D_ib * (dp_par_tau)
    dp_par_btau = -dr_eff[:, 6] * base_tau * phi_exact(r_shock[:, 6] * base_tau)
    dp_ib_base = -(1.0 - base_beta) * dp_par_btau  # positive when rates rise

    # 2. Baseline EVE, Duration, Duration Gap, Convexity per bank
    pv_a = np.sum(A, axis=0)  # (n_pad,)
    pv_l = np.sum(L, axis=0) + D_nib * e0_btau + D_ib
    bank_base_eve = pv_a - pv_l

    dur_c = tc * phi_exact(r0c * tc)  # (6,)
    conv_c = convexity_factor(r0c, tc)  # (6,)
    dur_btau = float(base_tau * phi_exact(r0_btau * base_tau))
    conv_btau = float(convexity_factor(r0_btau, base_tau))

    num_da = np.sum(A * dur_c[:, None], axis=0)
    num_ca = np.sum(A * conv_c[:, None], axis=0)
    num_dl = np.sum(L * dur_c[:, None], axis=0) + D_nib * e0_btau * base_tau + (1.0 - base_beta) * D_ib * dur_btau
    num_cl = (
        np.sum(L * conv_c[:, None], axis=0)
        + D_nib * e0_btau * (base_tau * base_tau)
        + (1.0 - base_beta) * D_ib * conv_btau
    )

    bank_dur_a = np.where(pv_a > 0.0, num_da / np.where(pv_a > 0.0, pv_a, 1.0), 0.0)
    bank_dur_l = np.where(pv_l > 0.0, num_dl / np.where(pv_l > 0.0, pv_l, 1.0), 0.0)
    bank_dur_gap = np.where(
        pv_a > 0.0,
        bank_dur_a - (pv_l / np.where(pv_a > 0.0, pv_a, 1.0)) * bank_dur_l,
        0.0,
    )
    bank_conv_a = np.where(pv_a > 0.0, num_ca / np.where(pv_a > 0.0, pv_a, 1.0), 0.0)
    bank_conv_l = np.where(pv_l > 0.0, num_cl / np.where(pv_l > 0.0, pv_l, 1.0), 0.0)

    # 3. Evaluate all 56 scenarios across all banks
    # dEVE_contract[s, i] = sum_{k=0..5} G[k, i] * dp_contract[s, k]
    deve_contract = np.zeros((56, n_pad), dtype=np.float64)
    for k in range(6):
        deve_contract += dp_contract[:, k : k + 1] * G[k : k + 1, :]
    deve_all = deve_contract + dp_nib_base[:, None] * D_nib[None, :] + dp_ib_base[:, None] * D_ib[None, :]

    bank_deve_basel = deve_all[0:6].copy()
    bank_worst_deve = np.min(bank_deve_basel, axis=0)
    bank_worst_pct_t1 = bank_worst_deve / T1
    bank_max_abs_pct_t1 = np.max(np.abs(bank_deve_basel), axis=0) / T1

    # 12-month NII for 6 Basel scenarios
    # dNII[s, i] = 0.875 * G[0, i] * dr_eff[s, 0] + 0.375 * G[1, i] * dr_eff[s, 1] - base_beta * D_ib[i] * dr_eff[s, 7]
    bank_dnii_basel = (
        0.875 * dr_eff[0:6, 0:1] * G[0:1, :]
        + 0.375 * dr_eff[0:6, 1:2] * G[1:2, :]
        - base_beta * dr_eff[0:6, 7:8] * D_ib[None, :]
    )

    # Mask valid banks [0:n] for system-wide aggregates
    sl = slice(0, n)
    sys_total_assets = float(np.sum(ASSET[sl]))
    sys_total_t1 = float(np.sum(T1[sl]))
    sys_base_eve = float(np.sum(bank_base_eve[sl]))
    sys_worst_deve_sum = float(np.sum(bank_worst_deve[sl]))

    adverse_mask = bank_worst_deve[sl] < (-thresh * T1[sl])
    abs_mask = np.max(np.abs(bank_deve_basel[:, sl]), axis=0) > (thresh * T1[sl])
    outlier_adverse_count = int(np.sum(adverse_mask))
    outlier_abs_count = int(np.sum(abs_mask))
    sys_outlier_assets = float(np.sum(ASSET[sl][adverse_mask]))

    sys_scen_deve = np.sum(deve_all[:, sl], axis=1)  # (56,)
    sys_scen_outliers = np.sum(deve_all[:, sl] < (-thresh * T1[sl])[None, :], axis=1).astype(np.uint32)
    sys_basel_dnii = np.sum(bank_dnii_basel[:, sl], axis=1)  # (6,)
    sys_par_up_dnii = float(sys_basel_dnii[0])
    sys_par_dn_dnii = float(sys_basel_dnii[1])

    # 4. 5x5 Behavioral Sweep: tau_grid[5] x beta_grid[5] across all 6 Basel scenarios and all banks
    sweep_deve_sum = np.empty(25, dtype=np.float64)
    sweep_outlier_cnt = np.empty(25, dtype=np.uint32)
    sweep_outlier_assets = np.empty(25, dtype=np.float64)
    sweep_par_up_dnii = np.empty(25, dtype=np.float64)
    sweep_par_dn_dnii = np.empty(25, dtype=np.float64)

    deve_c_basel = deve_contract[0:6, sl]  # (6, n)
    g0_sum = float(np.sum(G[0, sl]))
    g1_sum = float(np.sum(G[1, sl]))
    dib_sum = float(np.sum(D_ib[sl]))
    t1_thresh = -thresh * T1[sl]

    for ti, tau in enumerate(inp["tau_grid"]):
        r0_t = float(inp["r0_tau_grid"][ti])
        dr_raw_t = basel_shock_scalars(np.array([tau]), r_par, r_short, r_long)[:, 0]  # (6,)
        rs_t = np.maximum(r_floor, r0_t + dr_raw_t)
        dr_eff_t = rs_t - r0_t
        e0_t = float(np.exp(-r0_t * tau))
        es_t = np.exp(-rs_t * tau)
        dp_nib_t = -(es_t - e0_t)  # (6,)
        dp_par_t = -dr_eff_t * tau * phi_exact(rs_t * tau)  # (6,)

        for bi, beta in enumerate(inp["beta_grid"]):
            idx = ti * 5 + bi
            dp_ib_t = -(1.0 - beta) * dp_par_t
            deve_b = deve_c_basel + dp_nib_t[:, None] * D_nib[None, sl] + dp_ib_t[:, None] * D_ib[None, sl]
            worst_b = np.min(deve_b, axis=0)
            omask = worst_b < t1_thresh
            sweep_deve_sum[idx] = float(np.sum(worst_b))
            sweep_outlier_cnt[idx] = int(np.sum(omask))
            sweep_outlier_assets[idx] = float(np.sum(ASSET[sl][omask]))
            sweep_par_up_dnii[idx] = (
                0.875 * g0_sum * dr_eff[0, 0] + 0.375 * g1_sum * dr_eff[0, 1] - beta * dib_sum * dr_eff[0, 7]
            )
            sweep_par_dn_dnii[idx] = (
                0.875 * g0_sum * dr_eff[1, 0] + 0.375 * g1_sum * dr_eff[1, 1] - beta * dib_sum * dr_eff[1, 7]
            )

    elapsed_ns = time.perf_counter_ns() - t0_ns

    return {
        "n_banks": n,
        "n_pad": n_pad,
        "outlier_adverse_count": outlier_adverse_count,
        "outlier_abs_count": outlier_abs_count,
        "cntfrq_hz": 1_000_000_000,
        "compute_ticks": elapsed_ns,
        "sys_total_assets": sys_total_assets,
        "sys_total_t1": sys_total_t1,
        "sys_base_eve": sys_base_eve,
        "sys_worst_deve_sum": sys_worst_deve_sum,
        "sys_outlier_assets": sys_outlier_assets,
        "sys_par_up_dnii": sys_par_up_dnii,
        "sys_par_dn_dnii": sys_par_dn_dnii,
        "sys_scen_deve": sys_scen_deve,
        "sys_scen_outliers": sys_scen_outliers,
        "sys_basel_dnii": sys_basel_dnii,
        "sweep_deve_sum": sweep_deve_sum,
        "sweep_outlier_cnt": sweep_outlier_cnt,
        "sweep_outlier_assets": sweep_outlier_assets,
        "sweep_par_up_dnii": sweep_par_up_dnii,
        "sweep_par_dn_dnii": sweep_par_dn_dnii,
        "bank_base_eve": bank_base_eve,
        "bank_dur_a": bank_dur_a,
        "bank_dur_l": bank_dur_l,
        "bank_dur_gap": bank_dur_gap,
        "bank_conv_a": bank_conv_a,
        "bank_conv_l": bank_conv_l,
        "bank_worst_deve": bank_worst_deve,
        "bank_worst_pct_t1": bank_worst_pct_t1,
        "bank_max_abs_pct_t1": bank_max_abs_pct_t1,
        "bank_deve_basel": bank_deve_basel,
        "bank_dnii_basel": bank_dnii_basel,
    }


def write_output(res: dict, path: pathlib.Path) -> None:
    buf = bytearray()
    buf += struct.pack(
        OUTPUT_HEADER_FMT,
        b"IRRO",
        1,
        res["n_banks"],
        res["n_pad"],
        56,
        5,
        5,
        res["outlier_adverse_count"],
        res["outlier_abs_count"],
        0,
        res["cntfrq_hz"],
        res["compute_ticks"],
        res["sys_total_assets"],
        res["sys_total_t1"],
        res["sys_base_eve"],
        res["sys_worst_deve_sum"],
        res["sys_outlier_assets"],
        res["sys_par_up_dnii"],
        res["sys_par_dn_dnii"],
        b"\x00" * 16,
    )
    assert len(buf) == OUTPUT_HEADER_SIZE
    buf += res["sys_scen_deve"].astype("<f8").tobytes()
    buf += res["sys_scen_outliers"].astype("<u4").tobytes()
    buf += res["sys_basel_dnii"].astype("<f8").tobytes()
    buf += res["sweep_deve_sum"].astype("<f8").tobytes()
    buf += res["sweep_outlier_cnt"].astype("<u4").tobytes()
    buf += b"\x00" * 4
    buf += res["sweep_outlier_assets"].astype("<f8").tobytes()
    buf += res["sweep_par_up_dnii"].astype("<f8").tobytes()
    buf += res["sweep_par_dn_dnii"].astype("<f8").tobytes()
    buf += b"\x00" * 8
    assert len(buf) == OUTPUT_BANK_OFFSET

    for key in [
        "bank_base_eve",
        "bank_dur_a",
        "bank_dur_l",
        "bank_dur_gap",
        "bank_conv_a",
        "bank_conv_l",
        "bank_worst_deve",
        "bank_worst_pct_t1",
        "bank_max_abs_pct_t1",
    ]:
        buf += res[key].astype("<f8").tobytes()
    buf += res["bank_deve_basel"].astype("<f8").tobytes()
    buf += res["bank_dnii_basel"].astype("<f8").tobytes()

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(buf))


def read_output(path: pathlib.Path) -> dict:
    raw = path.read_bytes()
    hdr = struct.unpack_from(OUTPUT_HEADER_FMT, raw, 0)
    magic, ver, n_banks, n_pad, n_scen, n_tau, n_beta, out_adv, out_abs, _res = hdr[:10]
    assert magic == b"IRRO" and ver == 1 and n_scen == 56 and n_tau == 5 and n_beta == 5
    cntfrq_hz, compute_ticks = hdr[10], hdr[11]
    (
        sys_total_assets,
        sys_total_t1,
        sys_base_eve,
        sys_worst_deve_sum,
        sys_outlier_assets,
        sys_par_up_dnii,
        sys_par_dn_dnii,
    ) = hdr[12:19]

    off = OUTPUT_HEADER_SIZE
    sys_scen_deve = np.frombuffer(raw, dtype="<f8", count=56, offset=off).copy()
    off += 56 * 8
    sys_scen_outliers = np.frombuffer(raw, dtype="<u4", count=56, offset=off).copy()
    off += 56 * 4
    sys_basel_dnii = np.frombuffer(raw, dtype="<f8", count=6, offset=off).copy()
    off += 6 * 8
    sweep_deve_sum = np.frombuffer(raw, dtype="<f8", count=25, offset=off).copy()
    off += 25 * 8
    sweep_outlier_cnt = np.frombuffer(raw, dtype="<u4", count=25, offset=off).copy()
    off += 25 * 4 + 4
    sweep_outlier_assets = np.frombuffer(raw, dtype="<f8", count=25, offset=off).copy()
    off += 25 * 8
    sweep_par_up_dnii = np.frombuffer(raw, dtype="<f8", count=25, offset=off).copy()
    off += 25 * 8
    sweep_par_dn_dnii = np.frombuffer(raw, dtype="<f8", count=25, offset=off).copy()
    off += 25 * 8 + 8
    assert off == OUTPUT_BANK_OFFSET

    def take_bank(n_arr: int = 1) -> np.ndarray:
        nonlocal off
        cnt = n_arr * n_pad
        arr = np.frombuffer(raw, dtype="<f8", count=cnt, offset=off).copy()
        off += cnt * 8
        return arr.reshape(n_arr, n_pad) if n_arr > 1 else arr

    res = {
        "n_banks": n_banks,
        "n_pad": n_pad,
        "outlier_adverse_count": out_adv,
        "outlier_abs_count": out_abs,
        "cntfrq_hz": cntfrq_hz,
        "compute_ticks": compute_ticks,
        "sys_total_assets": sys_total_assets,
        "sys_total_t1": sys_total_t1,
        "sys_base_eve": sys_base_eve,
        "sys_worst_deve_sum": sys_worst_deve_sum,
        "sys_outlier_assets": sys_outlier_assets,
        "sys_par_up_dnii": sys_par_up_dnii,
        "sys_par_dn_dnii": sys_par_dn_dnii,
        "sys_scen_deve": sys_scen_deve,
        "sys_scen_outliers": sys_scen_outliers,
        "sys_basel_dnii": sys_basel_dnii,
        "sweep_deve_sum": sweep_deve_sum,
        "sweep_outlier_cnt": sweep_outlier_cnt,
        "sweep_outlier_assets": sweep_outlier_assets,
        "sweep_par_up_dnii": sweep_par_up_dnii,
        "sweep_par_dn_dnii": sweep_par_dn_dnii,
        "bank_base_eve": take_bank(),
        "bank_dur_a": take_bank(),
        "bank_dur_l": take_bank(),
        "bank_dur_gap": take_bank(),
        "bank_conv_a": take_bank(),
        "bank_conv_l": take_bank(),
        "bank_worst_deve": take_bank(),
        "bank_worst_pct_t1": take_bank(),
        "bank_max_abs_pct_t1": take_bank(),
        "bank_deve_basel": take_bank(6),
        "bank_dnii_basel": take_bank(6),
    }
    assert off == len(raw)
    return res


def main() -> None:
    if len(sys.argv) != 3:
        sys.stderr.write("usage: oracle.py <input.bin> <output.bin>\n")
        raise SystemExit(1)
    inp = load_input(pathlib.Path(sys.argv[1]))
    res = compute_oracle(inp)
    write_output(res, pathlib.Path(sys.argv[2]))

    n = res["n_banks"]
    names = ["Parallel +200bp", "Parallel -200bp", "Steepener", "Flattener", "Short +300bp", "Short -300bp"]
    print(f"ORACLE_BANKS={n}")
    print(f"ORACLE_COMPUTE_NS={res['compute_ticks']}")
    print(f"SYS_TOTAL_ASSETS_USD_M={res['sys_total_assets']:.2f}")
    print(f"SYS_TOTAL_T1_USD_M={res['sys_total_t1']:.2f}")
    print(f"SYS_BASE_EVE_USD_M={res['sys_base_eve']:.2f}")
    print(f"OUTLIER_ADVERSE_COUNT={res['outlier_adverse_count']} ({100.0*res['outlier_adverse_count']/n:.2f}%)")
    print(f"OUTLIER_ABS_COUNT={res['outlier_abs_count']} ({100.0*res['outlier_abs_count']/n:.2f}%)")
    print(
        f"OUTLIER_ASSETS_USD_M={res['sys_outlier_assets']:.2f} "
        f"({100.0*res['sys_outlier_assets']/res['sys_total_assets']:.2f}% of sector)"
    )
    print(f"SYS_WORST_DEVE_USD_M={res['sys_worst_deve_sum']:.2f} ({100.0*res['sys_worst_deve_sum']/res['sys_total_t1']:.2f}% of T1)")
    for i, nm in enumerate(names):
        print(
            f"  [{i}] {nm:16s}: dEVE={res['sys_scen_deve'][i]/1e3:+9.2f}B "
            f"({100.0*res['sys_scen_deve'][i]/res['sys_total_t1']:+6.2f}% T1), "
            f"outliers={res['sys_scen_outliers'][i]:4d}, dNII={res['sys_basel_dnii'][i]/1e3:+8.2f}B"
        )
    print("Behavioral Sweep (tau_NMD x beta) -> Adverse Outlier Bank Count:")
    for ti, tau in enumerate(inp["tau_grid"]):
        row = " ".join(f"{int(res['sweep_outlier_cnt'][ti*5+bi]):5d}" for bi in range(5))
        print(f"  tau={tau:.1f}y: {row}")


if __name__ == "__main__":
    main()
