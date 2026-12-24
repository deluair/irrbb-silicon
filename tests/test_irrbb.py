#!/usr/bin/env python3
"""Comprehensive verification suite for deluair/irrbb-silicon.

Tests:
  1. Binary hygiene (<= 65,536 B, nm -u empty, codesign -vvv, otool -tvj NEON/register audit)
  2. Full 4,267-bank Q3 2026 FDIC + Fed GSW parity (< 1e-12 vs independent NumPy/SciPy oracle)
  3. Analytical second-order Duration + Convexity Taylor consistency check
  4. Edge-case bank counts (N=1, 2, 3, 4, 7) and binding 0.0% rate floor (Taylor phi fallback)
  5. Exact deterministic exit codes (1, 2, 3, 4, 5, 7) across ARM64, NEON-C, and Scalar-C:
     - NaN, sNaN, +Inf, -Inf in header, tables, and arrays -> exit 4
     - Same-path & symlink input==output aliasing -> exit 5 with input file intact!
"""

from __future__ import annotations

import hashlib
import os
import pathlib
import re
import struct
import subprocess
import sys
import tempfile

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from baselines.python.oracle import compute_oracle, load_input, read_output

BIN_ARM64 = ROOT / "dist" / "irrbb_arm64"
BIN_SIMD = ROOT / "build" / "irrbb_c_simd"
BIN_SCALAR = ROOT / "build" / "irrbb_c_scalar"
INPUT_BIN = ROOT / "data" / "irrbb_input.bin"


def _sha256(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_binary_hygiene_and_disassembly() -> None:
    print("[test 1] Binary hygiene, codesign, nm -u, and otool -tvj disassembly audit...")
    assert BIN_ARM64.exists(), f"Missing {BIN_ARM64}"
    sz = BIN_ARM64.stat().st_size
    assert sz <= 65536, f"Binary exceeds 65,536 B budget: {sz}"

    # nm -u must exit 0 and emit ZERO undefined external symbols
    nm_proc = subprocess.run(["nm", "-u", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert nm_proc.returncode == 0, f"nm -u failed: {nm_proc.stderr}"
    undef_lines = [ln for ln in nm_proc.stdout.splitlines() if ln.strip() and "no symbols" not in ln]
    assert len(undef_lines) == 0, f"Found undefined external symbols: {undef_lines}"

    # codesign -vvv must pass
    cs_proc = subprocess.run(["codesign", "-vvv", str(BIN_ARM64)], capture_output=True, text=True, check=False)
    assert cs_proc.returncode == 0, f"codesign failed: {cs_proc.stderr}"

    # Full otool -tvj scan
    dis = subprocess.check_output(["otool", "-tvj", str(BIN_ARM64)], text=True)
    insns = [ln for ln in dis.splitlines() if ln.startswith("0000000100")]
    assert len(insns) > 500, f"Unexpected instruction count: {len(insns)}"

    x18_hits = [ln for ln in insns if re.search(r"\b[xw]18\b", ln)]
    assert not x18_hits, f"Forbidden x18 register usage: {x18_hits[:5]}"

    unk_hits = [ln for ln in insns if ".long" in ln or "\tudf\t" in ln]
    assert not unk_hits, f"Unknown/invalid opcodes found: {unk_hits[:5]}"

    # Audit every SP / XZR / WZR occurrence to ensure zero reg-31 misuse
    sp_bad = []
    for ln in insns:
        parts = ln.split("\t")
        if len(parts) < 3:
            continue
        mnem = parts[1].strip()
        ops = parts[2].strip()
        if re.search(r"\bsp\b", ops):
            # Allowed SP instructions: stack adjust (add/sub sp, sp, #imm), mov x_d, sp, add x_d, sp, #imm,
            # stack load/store (ldr/str/stp/ldp ... [sp...])
            ok_sp = (
                (mnem in ("sub", "add") and ("sp, sp," in ops or re.match(r"x\d+,\s*sp,\s*#", ops)))
                or (mnem == "mov" and re.match(r"x\d+,\s*sp$", ops))
                or (mnem in ("ldr", "str", "stp", "ldp", "strb") and "[sp" in ops)
            )
            if not ok_sp:
                sp_bad.append(ln)
    assert not sp_bad, f"Suspicious SP usage: {sp_bad[:5]}"

    xzr_bad = [ln for ln in insns if re.search(r"\b[xw]zr\b", ln) and "cmp" not in ln and "mov" not in ln]
    assert not xzr_bad, f"Suspicious XZR/WZR usage: {xzr_bad[:5]}"

    neon_2d = [ln for ln in insns if ".2d" in ln]
    required_ops = ("fmla.2d", "fmul.2d", "fadd.2d", "fsub.2d", "fmin.2d", "fmax.2d", "fdiv.2d", "fabs.2d", "dup.2d")
    for op in required_ops:
        cnt = sum(1 for ln in neon_2d if op in ln)
        assert cnt > 0, f"Missing genuine NEON opcode {op}"
    print(f"  PASS: size={sz:,} B, insns={len(insns)}, neon_.2d={len(neon_2d)}, x18=0, sp_bad=0, xzr_bad=0, nm -u empty, codesign valid")


def _compare_outputs(ref: dict, got: dict, label: str, tol: float = 1e-12) -> float:
    n = ref["n_banks"]
    assert got["n_banks"] == n
    assert got["outlier_adverse_count"] == ref["outlier_adverse_count"], (
        f"{label}: adverse outlier count {got['outlier_adverse_count']} != {ref['outlier_adverse_count']}"
    )
    assert got["outlier_abs_count"] == ref["outlier_abs_count"], (
        f"{label}: abs outlier count {got['outlier_abs_count']} != {ref['outlier_abs_count']}"
    )
    assert got["cntfrq_hz"] > 0 and got["compute_ticks"] > 0

    max_rel = 0.0
    for k in (
        "sys_total_assets", "sys_total_t1", "sys_base_eve", "sys_worst_deve_sum",
        "sys_outlier_assets", "sys_par_up_dnii", "sys_par_dn_dnii",
    ):
        rel = abs(got[k] - ref[k]) / max(abs(ref[k]), 1.0)
        assert rel < tol, f"{label} {k}: rel={rel:.3e} >= {tol}"
        max_rel = max(max_rel, rel)

    for k in (
        "sys_scen_deve", "sys_basel_dnii", "sweep_deve_sum",
        "sweep_outlier_assets", "sweep_par_up_dnii", "sweep_par_dn_dnii",
    ):
        rel = float(np.max(np.abs(got[k] - ref[k]) / np.maximum(np.abs(ref[k]), 1.0)))
        assert rel < tol, f"{label} {k}: max_rel={rel:.3e} >= {tol}"
        max_rel = max(max_rel, rel)

    for k in ("sys_scen_outliers", "sweep_outlier_cnt"):
        assert np.array_equal(got[k], ref[k]), f"{label} {k} integer mismatch"

    for k in (
        "bank_base_eve", "bank_dur_a", "bank_dur_l", "bank_dur_gap",
        "bank_conv_a", "bank_conv_l", "bank_worst_deve",
        "bank_worst_pct_t1", "bank_max_abs_pct_t1", "bank_deve_basel", "bank_dnii_basel",
    ):
        ov = ref[k][..., :n]
        gv = got[k][..., :n]
        rel = float(np.max(np.abs(gv - ov) / np.maximum(np.abs(ov), 1.0)))
        assert rel < tol, f"{label} {k}: max_rel={rel:.3e} >= {tol}"
        max_rel = max(max_rel, rel)
    return max_rel


def test_full_dataset_parity() -> None:
    print("[test 2] Full 4,267-bank Q3 2026 parity (< 1e-12) across ARM64, NEON-C, Scalar-C vs Oracle...")
    inp = load_input(INPUT_BIN)
    ref = compute_oracle(inp)
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_SIMD), ("scalar_c", BIN_SCALAR)):
            outp = tdp / f"{name}.bin"
            proc = subprocess.run([str(exe), str(INPUT_BIN), str(outp)], capture_output=True, text=True, check=False)
            assert proc.returncode == 0, f"{name} exited {proc.returncode}: {proc.stderr}"
            got = read_output(outp)
            mrel = _compare_outputs(ref, got, name, tol=1e-12)
            print(f"  PASS {name:8s}: max_rel={mrel:.3e} (< 1e-12), freq={got['cntfrq_hz']:,} Hz, ticks={got['compute_ticks']:,}")


def test_taylor_duration_convexity_consistency() -> None:
    print("[test 3] Independent 2nd-order Duration+Convexity Taylor verification...")
    inp = load_input(INPUT_BIN)
    # Build tiny synthetic perturbation with r_parallel = +0.1 bp (1e-5) so cubic remainder O(t^3*dr^2) < 1e-7
    raw = bytearray(INPUT_BIN.read_bytes())
    struct.pack_into("<d", raw, 32, 1e-5)  # +0.1 bp parallel shock
    with tempfile.TemporaryDirectory() as td:
        p_in = pathlib.Path(td) / "tiny_01bp.bin"
        p_out = pathlib.Path(td) / "tiny_01bp_out.bin"
        p_in.write_bytes(bytes(raw))
        proc = subprocess.run([str(BIN_ARM64), str(p_in), str(p_out)], capture_output=True, text=True, check=False)
        assert proc.returncode == 0
        res = read_output(p_out)

    n = res["n_banks"]
    dr = 1e-5
    e0_btau = float(np.exp(-inp["r0_base_tau"] * inp["base_tau"]))
    pva = np.sum(inp["A"][:, :n], axis=0)
    pvl = np.sum(inp["L"][:, :n], axis=0) + inp["D_nib"][:n] * e0_btau + inp["D_ib"][:n]
    deve_exact = res["bank_deve_basel"][0, :n]
    deve_taylor2 = (
        -(pva * res["bank_dur_a"][:n] - pvl * res["bank_dur_l"][:n]) * dr
        + 0.5 * (pva * res["bank_conv_a"][:n] - pvl * res["bank_conv_l"][:n]) * (dr * dr)
    )
    rel_err = float(np.max(np.abs(deve_exact - deve_taylor2) / np.maximum((pva + pvl) * dr, 1.0)))
    assert rel_err < 1e-7, f"Taylor 2nd-order mismatch: {rel_err:.3e}"
    # Also verify DurGap = DurA - (PV_L/PV_A)*DurL for all banks with PV_A > 0
    pos = pva > 0.0
    dg_err = float(
        np.max(
            np.abs(
                res["bank_dur_gap"][:n][pos]
                - (res["bank_dur_a"][:n][pos] - (pvl[pos] / pva[pos]) * res["bank_dur_l"][:n][pos])
            )
        )
    )
    assert dg_err < 1e-12, f"DurGap algebraic identity error: {dg_err:.3e}"
    print(f"  PASS: 0.1 bp parallel shock matches 2nd-order Duration+Convexity Taylor to rel={rel_err:.3e} (all {n} banks)")


def _make_synthetic_input(n_banks: int, rate_floor: float = -0.01) -> bytes:
    n_pad = (n_banks + 1) & ~1
    rng = np.random.default_rng(20260930 + n_banks)
    hdr = struct.pack(
        "<4sIIIIIIIdddddddddd16s",
        b"IRRB", 1, n_banks, n_pad, 50, 5, 5, 0,
        0.0200, 0.0300, 0.0225, rate_floor, 3.0, 0.50, 0.15, 0.042, 0.048, 0.0, b"\x00" * 16,
    )
    tc = [0.125, 0.625, 2.0, 4.0, 10.0, 20.0]
    r0c = [0.043, 0.045, 0.048, 0.050, 0.053, 0.057]
    sd = [(-300 + 30 * i) / 10000.0 for i in range(25)] + [sv / 10000.0 for sv in [-300, -150, 0, 150, 300] for _ in range(5)]
    sl = [(-300 + 30 * i) / 10000.0 for i in range(25)] + [lv / 10000.0 for _ in range(5) for lv in [-225, -112.5, 0, 112.5, 225]]
    tg = [0.0, 1.0, 2.0, 3.0, 5.0]
    r0t = [0.042, 0.046, 0.048, 0.049, 0.051]
    bg = [0.20, 0.35, 0.50, 0.65, 0.80]
    buf = bytearray(hdr)
    buf += struct.pack("<6d6d50d50d5d5d5d8x", *tc, *r0c, *sd, *sl, *tg, *r0t, *bg)
    assert len(buf) == 1152
    for arr_idx in range(16):
        vals = rng.uniform(10.0, 500.0, size=n_banks).tolist()
        if n_pad > n_banks:
            vals.append(1.0 if arr_idx in (14, 15) else 0.0)
        buf += struct.pack(f"<{n_pad}d", *vals)
    return bytes(buf)


def test_edge_sizes_and_zero_floor() -> None:
    print("[test 4] Edge bank counts (N=1, 2, 3, 4, 7) and binding 0.0% rate floor (Taylor phi branch)...")
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        for n_banks, rfloor in ((1, -0.01), (2, -0.01), (3, 0.0), (4, 0.0), (7, 0.06)):
            p_in = tdp / f"syn_{n_banks}_{rfloor}.bin"
            p_in.write_bytes(_make_synthetic_input(n_banks, rate_floor=rfloor))
            ref = compute_oracle(load_input(p_in))
            for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_SIMD), ("scalar_c", BIN_SCALAR)):
                p_out = tdp / f"out_{name}_{n_banks}_{rfloor}.bin"
                proc = subprocess.run([str(exe), str(p_in), str(p_out)], capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"{name} N={n_banks} floor={rfloor} rc={proc.returncode}"
                _compare_outputs(ref, read_output(p_out), f"{name}_N{n_banks}_f{rfloor}", tol=1e-12)
    print("  PASS: all edge bank counts & binding 0.0% / +6.0% floors match oracle to < 1e-12")


def test_exact_exit_codes_and_guards() -> None:
    print("[test 5] Exact deterministic exit codes (1,2,3,4,5,7), NaN/Inf rejection, and aliasing guard...")
    valid_bytes = _make_synthetic_input(5)
    with tempfile.TemporaryDirectory() as td:
        tdp = pathlib.Path(td)
        good_in = tdp / "good.bin"
        good_in.write_bytes(valid_bytes)
        good_sha = _sha256(good_in)
        sym_in = tdp / "sym_good.bin"
        os.symlink(good_in, sym_in)

        # Prepare malformed inputs
        trunc_in = tdp / "trunc.bin"
        trunc_in.write_bytes(valid_bytes[:500])

        bad_magic = tdp / "bad_magic.bin"
        b = bytearray(valid_bytes)
        b[0:4] = b"NOPE"
        bad_magic.write_bytes(bytes(b))

        bad_ver = tdp / "bad_ver.bin"
        b = bytearray(valid_bytes)
        struct.pack_into("<I", b, 4, 2)
        bad_ver.write_bytes(bytes(b))

        bad_nb0 = tdp / "bad_nb0.bin"
        b = bytearray(valid_bytes)
        struct.pack_into("<I", b, 8, 0)
        bad_nb0.write_bytes(bytes(b))

        bad_nb_ovf = tdp / "bad_nb_ovf.bin"
        b = bytearray(valid_bytes)
        struct.pack_into("<II", b, 8, 2_000_000, 2_000_000)
        bad_nb_ovf.write_bytes(bytes(b))

        bad_size = tdp / "bad_size.bin"
        bad_size.write_bytes(valid_bytes + b"\x00" * 8)

        # NaN, sNaN, +Inf, -Inf in header, table, and bank array -> ALL must exit 4!
        nonfinite_files: list[tuple[str, pathlib.Path]] = []
        for tag, bits, offset in (
            ("hdr_qnan", 0x7FF8000000000000, 32),
            ("hdr_snan", 0x7FF0000000000001, 40),
            ("hdr_pinf", 0x7FF0000000000000, 48),
            ("hdr_ninf", 0xFFF0000000000000, 56),
            ("tbl_pinf", 0x7FF0000000000000, 128),
            ("tbl_qnan", 0x7FF8000000000000, 224),
            ("arr_ninf", 0xFFF0000000000000, 1152),
            ("arr_qnan", 0x7FF8000000000000, len(valid_bytes) - 16),
        ):
            p = tdp / f"{tag}.bin"
            b = bytearray(valid_bytes)
            struct.pack_into("<Q", b, offset, bits)
            p.write_bytes(bytes(b))
            nonfinite_files.append((tag, p))

        # Domain violations -> exit 4
        bad_t1 = tdp / "bad_t1.bin"
        b = bytearray(valid_bytes)
        # T1 is array index 14; n_pad=6 -> offset 1152 + 14*6*8 = 1824
        struct.pack_into("<d", b, 1152 + 14 * 6 * 8, 0.0)
        bad_t1.write_bytes(bytes(b))

        bad_beta = tdp / "bad_beta.bin"
        b = bytearray(valid_bytes)
        struct.pack_into("<d", b, 72, 1.25)
        bad_beta.write_bytes(bytes(b))

        out_ok = tdp / "out_ok.bin"
        bad_out = tdp / "nonexistent_dir_xyz" / "out.bin"

        for name, exe in (("arm64", BIN_ARM64), ("neon_c", BIN_SIMD), ("scalar_c", BIN_SCALAR)):
            def run_rc(args: list[str], binary: pathlib.Path = exe) -> int:
                return subprocess.run([str(binary), *args], capture_output=True, check=False).returncode

            # Exact exit 1: bad argc
            assert run_rc([]) == 1, f"{name}: 0 args"
            assert run_rc([str(good_in)]) == 1, f"{name}: 1 arg"
            assert run_rc([str(good_in), str(out_ok), "extra"]) == 1, f"{name}: 3 args"

            # Exact exit 2: missing or truncated input
            assert run_rc([str(tdp / "missing.bin"), str(out_ok)]) == 2, f"{name}: missing"
            assert run_rc([str(trunc_in), str(out_ok)]) == 2, f"{name}: truncated"

            # Exact exit 3: bad header / overflow / size mismatch
            for label_h, path_h in (
                ("magic", bad_magic), ("ver", bad_ver), ("nb0", bad_nb0),
                ("nb_ovf", bad_nb_ovf), ("size", bad_size),
            ):
                assert run_rc([str(path_h), str(out_ok)]) == 3, f"{name}: {label_h}"

            # Exact exit 4: NaN / sNaN / +Inf / -Inf / bad domain
            for tag, p in nonfinite_files:
                assert run_rc([str(p), str(out_ok)]) == 4, f"{name}: {tag}"
            assert run_rc([str(bad_t1), str(out_ok)]) == 4, f"{name}: bad_t1"
            assert run_rc([str(bad_beta), str(out_ok)]) == 4, f"{name}: bad_beta"

            # Exact exit 5: input == output aliasing (same path AND symlink!) + verify NO truncation!
            assert run_rc([str(good_in), str(good_in)]) == 5, f"{name}: same-path alias"
            assert _sha256(good_in) == good_sha, f"{name}: input file modified on same-path alias!"
            assert run_rc([str(good_in), str(sym_in)]) == 5, f"{name}: symlink alias"
            assert _sha256(good_in) == good_sha, f"{name}: input file modified on symlink alias!"

            # Exact exit 7: unwritable output path
            assert run_rc([str(good_in), str(bad_out)]) == 7, f"{name}: bad output dir"

            print(f"  PASS {name:8s}: all exact exit codes (1,2,3,4,5,7) + NaN/Inf + aliasing verified!")


def main() -> None:
    test_binary_hygiene_and_disassembly()
    test_full_dataset_parity()
    test_taylor_duration_convexity_consistency()
    test_edge_sizes_and_zero_floor()
    test_exact_exit_codes_and_guards()
    print("\nALL TESTS PASSED (100%)!")


if __name__ == "__main__":
    main()
