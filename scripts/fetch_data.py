#!/usr/bin/env python3
"""Primary-source FDIC Call Report (Q3 2026) + Federal Reserve GSW Treasury yield curve fetcher & verifier.

Default mode (`--verify` or no flags) is STRICTLY READ-ONLY and fails closed if
`data/manifest.json` is missing, empty, or has any SHA-256 mismatch.

Usage:
  python3 scripts/fetch_data.py                 # read-only verification (fail-closed)
  python3 scripts/fetch_data.py --verify        # explicit read-only verification
  python3 scripts/fetch_data.py --build-input   # rebuild data/irrbb_input.bin offline from pinned CSV/JSON & verify
  python3 scripts/fetch_data.py --download      # fetch fresh primary-source data from FDIC + Fed & write manifest
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import math
import pathlib
import struct
import urllib.parse
import urllib.request

ROOT = pathlib.Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
MANIFEST_PATH = DATA_DIR / "manifest.json"
FDIC_CSV_PATH = DATA_DIR / "fdic_call_2026q3.csv"
GSW_2026_CSV_PATH = DATA_DIR / "fed_gsw_2026.csv"
GSW_CURVE_JSON_PATH = DATA_DIR / "fed_gsw_2026q3.json"
INPUT_BIN_PATH = DATA_DIR / "irrbb_input.bin"

REPDTE = "20260930"
GSW_TARGET_DATE = "2026-09-30"
FDIC_API_BASE = "https://api.fdic.gov/banks/financials"
FED_GSW_URL = "https://www.federalreserve.gov/data/yield-curve-tables/feds200628.csv"

# Exact 2026-01-01 Basel SRP31 USD interest-rate shocks (BCBS d578, July 2024 recalibration)
BASEL_2026_R_PARALLEL = 0.0200  # +/-200 bp
BASEL_2026_R_SHORT = 0.0300  # +/-300 bp
BASEL_2026_R_LONG = 0.0225  # 225 bp (increased from 150 bp effective 2026-01-01)
DEFAULT_RATE_FLOOR = -0.0100  # -1.0% Basel post-shock floor
DEFAULT_BASE_TAU = 3.0  # 3.0 yr core behavioral NMD maturity baseline
DEFAULT_BASE_BETA = 0.50  # 50% interest-bearing NMD pass-through beta baseline
DEFAULT_OUTLIER_THRESH = 0.15  # 15% of Tier 1 capital (Basel SRP31.91 benchmark)

# 6 contractual repricing bucket midpoints (years) aligned to FFIEC Call Report RC-B/RC-C/RC-E/RC-M
T_CONTRACT = [0.125, 0.625, 2.0, 4.0, 10.0, 20.0]
TAU_GRID = [0.0, 1.0, 2.0, 3.0, 5.0]
BETA_GRID = [0.20, 0.35, 0.50, 0.65, 0.80]

FDIC_FIELDS = [
    "CERT",
    "NAME",
    "STALP",
    "REPDTE",
    "ASSET",
    "LIAB",
    "EQ",
    "RBCT1J",
    "RBCT1W",
    "NIMY",
    "INTINC",
    "EINTEXP",
    "CHBAL",
    "CHBALI",
    "CHBALNI",
    "FREPO",
    "SC",
    "SCNM3LES",
    "SCNM3T12",
    "SCNM1T3",
    "SCNM3T5",
    "SCNM5T15",
    "SCNMOV15",
    "SCPT3LES",
    "SCPT3T12",
    "SCPT1T3",
    "SCPT3T5",
    "SCPT5T15",
    "SCPTOV15",
    "SCOOV3Y",
    "LNLSNET",
    "LNRS3LES",
    "LNRS3T12",
    "LNRS1T3",
    "LNRS3T5",
    "LNRS5T15",
    "LNRSOV15",
    "LNOT3LES",
    "LNOT3T12",
    "LNOT1T3",
    "LNOT3T5",
    "LNOT5T15",
    "LNOTOV15",
    "DEP",
    "NTRTIME",
    "CD3LESS",
    "CD3T12S",
    "CD1T3S",
    "CDOV3S",
    "CD3LES",
    "CD3T12",
    "CD1T3",
    "CDOV3",
    "DEPNI",
    "FREPP",
    "OTHBRF",
    "OTBFH1L",
    "OTBFH1T3",
    "OTBFH3T5",
    "OTBFHOV5",
    "OTBOT1L",
    "OTBOT1T3",
    "OTBOT3T5",
    "OTBOTOV5",
    "SUBND",
]


def sha256_file(path: pathlib.Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def gsw_zero_rate(t: float, beta0: float, beta1: float, beta2: float, beta3: float, tau1: float, tau2: float) -> float:
    """Evaluate exact Federal Reserve Gurkaynak-Sack-Wright (2007) continuously compounded zero yield (decimal).

    Note: Fed feds200628.csv reports BETA0..BETA3 in percentage points (e.g. 4.5 = 4.5% = 0.045).
    At t -> 0+, y(0+) = (beta0 + beta1) / 100.
    """
    if t <= 1e-12:
        return (beta0 + beta1) / 100.0
    x1 = t / tau1
    x2 = t / tau2
    f1 = (1.0 - math.exp(-x1)) / x1
    f2 = f1 - math.exp(-x1)
    f3 = (1.0 - math.exp(-x2)) / x2 - math.exp(-x2)
    return (beta0 + beta1 * f1 + beta2 * f2 + beta3 * f3) / 100.0


def build_stress_grid() -> tuple[list[float], list[float]]:
    """Deterministic 50-scenario custom stress grid (25 parallel shifts + 25 twist scenarios).

    Each scenario m uses Basel basis: dR_m(t) = dshort[m] * exp(-t/4) + dlong[m] * (1 - exp(-t/4)).
    """
    dshort: list[float] = []
    dlong: list[float] = []
    # 25 parallel scenarios: -300 bp to +400 bp in uniform steps (except skip exact 0? include -300..+400)
    # Use 25 evenly spaced parallel shifts: -300 bp to +300 bp in 25 bp steps -> 25 values!
    # Wait: let's cover -300 bp to +420 bp in 30 bp steps: -300, -270, ..., +420 (25 points, spans SVB +400 bp!)
    for i in range(25):
        bp = -300.0 + 30.0 * i  # -300 bp .. +420 bp
        r = bp / 10000.0
        dshort.append(r)
        dlong.append(r)
    # 25 twist scenarios: 5x5 grid of (short in {-300, -150, 0, +150, +300} bp) x (long in {-225, -112.5, 0, +112.5, +225} bp)
    short_vals = [-300.0, -150.0, 0.0, 150.0, 300.0]
    long_vals = [-225.0, -112.5, 0.0, 112.5, 225.0]
    for sv in short_vals:
        for lv in long_vals:
            dshort.append(sv / 10000.0)
            dlong.append(lv / 10000.0)
    assert len(dshort) == 50 and len(dlong) == 50
    return dshort, dlong


def _fnum(row: dict[str, str], key: str) -> float:
    val = row.get(key, "")
    if val is None or val == "":
        return 0.0
    v = float(val)
    return v if math.isfinite(v) else 0.0


def build_input_binary(fdic_csv: pathlib.Path, gsw_json: pathlib.Path, out_bin: pathlib.Path) -> dict:
    """Deterministically pack FDIC Q3 2026 CSV + Fed GSW Q3 2026 curve into 16-byte-aligned `irrbb_input.bin`."""
    curve = json.loads(gsw_json.read_text(encoding="utf-8"))
    b0 = float(curve["BETA0"])
    b1 = float(curve["BETA1"])
    b2 = float(curve["BETA2"])
    b3 = float(curve["BETA3"])
    t1 = float(curve["TAU1"])
    t2 = float(curve["TAU2"])

    r0_overnight = gsw_zero_rate(0.0, b0, b1, b2, b3, t1, t2)
    r0_base_tau = gsw_zero_rate(DEFAULT_BASE_TAU, b0, b1, b2, b3, t1, t2)
    r0_contract = [gsw_zero_rate(t, b0, b1, b2, b3, t1, t2) for t in T_CONTRACT]
    r0_tau_grid = [gsw_zero_rate(t, b0, b1, b2, b3, t1, t2) for t in TAU_GRID]
    stress_dshort, stress_dlong = build_stress_grid()

    banks: list[dict[str, float]] = []
    with fdic_csv.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            asset_k = _fnum(row, "ASSET")
            t1_k = _fnum(row, "RBCT1J")
            if asset_k <= 0.0 or t1_k <= 0.0:
                continue

            # Convert FDIC thousands ($K) -> millions ($M)
            scale = 1.0 / 1000.0
            a0 = max(
                0.0,
                _fnum(row, "CHBALI")
                + _fnum(row, "FREPO")
                + _fnum(row, "SCNM3LES")
                + _fnum(row, "SCPT3LES")
                + _fnum(row, "LNRS3LES")
                + _fnum(row, "LNOT3LES"),
            ) * scale
            a1 = max(
                0.0,
                _fnum(row, "SCNM3T12")
                + _fnum(row, "SCPT3T12")
                + _fnum(row, "LNRS3T12")
                + _fnum(row, "LNOT3T12"),
            ) * scale
            a2 = max(
                0.0,
                _fnum(row, "SCNM1T3")
                + _fnum(row, "SCPT1T3")
                + _fnum(row, "LNRS1T3")
                + _fnum(row, "LNOT1T3"),
            ) * scale
            a3 = max(
                0.0,
                _fnum(row, "SCNM3T5")
                + _fnum(row, "SCPT3T5")
                + _fnum(row, "SCOOV3Y")
                + _fnum(row, "LNRS3T5")
                + _fnum(row, "LNOT3T5"),
            ) * scale
            a4 = max(
                0.0,
                _fnum(row, "SCNM5T15")
                + _fnum(row, "SCPT5T15")
                + _fnum(row, "LNRS5T15")
                + _fnum(row, "LNOT5T15"),
            ) * scale
            a5 = max(
                0.0,
                _fnum(row, "SCNMOV15")
                + _fnum(row, "SCPTOV15")
                + _fnum(row, "LNRSOV15")
                + _fnum(row, "LNOTOV15"),
            ) * scale

            cd0 = _fnum(row, "CD3LESS") + _fnum(row, "CD3LES")
            cd1 = _fnum(row, "CD3T12S") + _fnum(row, "CD3T12")
            cd2 = _fnum(row, "CD1T3S") + _fnum(row, "CD1T3")
            cd3 = _fnum(row, "CDOV3S") + _fnum(row, "CDOV3")
            cd_total = cd0 + cd1 + cd2 + cd3

            l0 = max(0.0, _fnum(row, "FREPP") + cd0) * scale
            l1 = max(0.0, cd1 + _fnum(row, "OTBFH1L") + _fnum(row, "OTBOT1L")) * scale
            l2 = max(0.0, cd2 + _fnum(row, "OTBFH1T3") + _fnum(row, "OTBOT1T3")) * scale
            l3 = max(0.0, cd3 + _fnum(row, "OTBFH3T5") + _fnum(row, "OTBOT3T5")) * scale
            l4 = max(0.0, _fnum(row, "OTBFHOV5") + _fnum(row, "OTBOTOV5") + _fnum(row, "SUBND")) * scale
            l5 = 0.0

            dep_k = max(0.0, _fnum(row, "DEP"))
            depni_k = max(0.0, min(dep_k, _fnum(row, "DEPNI")))
            # Non-maturity deposits = total deposits - time deposits; split into NIB and IB
            nmd_total_k = max(0.0, dep_k - cd_total)
            d_nib = min(nmd_total_k, depni_k) * scale
            d_ib = max(0.0, nmd_total_k - min(nmd_total_k, depni_k)) * scale

            banks.append(
                {
                    "A0": a0,
                    "A1": a1,
                    "A2": a2,
                    "A3": a3,
                    "A4": a4,
                    "A5": a5,
                    "L0": l0,
                    "L1": l1,
                    "L2": l2,
                    "L3": l3,
                    "L4": l4,
                    "L5": l5,
                    "D_nib": d_nib,
                    "D_ib": d_ib,
                    "T1": t1_k * scale,
                    "ASSET": asset_k * scale,
                }
            )

    n_banks = len(banks)
    if n_banks == 0:
        raise RuntimeError("No valid banks parsed from FDIC CSV")
    n_pad = (n_banks + 1) & ~1

    buf = bytearray()
    # 128-byte header
    buf += struct.pack(
        "<4sIIIIIIIdddddddddd16s",
        b"IRRB",
        1,
        n_banks,
        n_pad,
        50,
        5,
        5,
        0,
        BASEL_2026_R_PARALLEL,
        BASEL_2026_R_SHORT,
        BASEL_2026_R_LONG,
        DEFAULT_RATE_FLOOR,
        DEFAULT_BASE_TAU,
        DEFAULT_BASE_BETA,
        DEFAULT_OUTLIER_THRESH,
        r0_overnight,
        r0_base_tau,
        0.0,  # nmd_nib_pass_through
        b"\x00" * 16,
    )
    assert len(buf) == 128

    # Parameter tables (1024 bytes -> offset 1152, 16-byte aligned)
    buf += struct.pack("<6d", *T_CONTRACT)
    buf += struct.pack("<6d", *r0_contract)
    buf += struct.pack("<50d", *stress_dshort)
    buf += struct.pack("<50d", *stress_dlong)
    buf += struct.pack("<5d", *TAU_GRID)
    buf += struct.pack("<5d", *r0_tau_grid)
    buf += struct.pack("<5d", *BETA_GRID)
    buf += b"\x00" * 8
    assert len(buf) == 1152

    keys = ["A0", "A1", "A2", "A3", "A4", "A5", "L0", "L1", "L2", "L3", "L4", "L5", "D_nib", "D_ib", "T1", "ASSET"]
    for key in keys:
        vals = [b[key] for b in banks]
        if n_pad > n_banks:
            # Safe positive sentinel for T1 and ASSET in unused padding slot; 0.0 for all balances
            vals.append(1.0 if key in ("T1", "ASSET") else 0.0)
        buf += struct.pack(f"<{n_pad}d", *vals)

    expected_bytes = 1152 + 16 * n_pad * 8
    assert len(buf) == expected_bytes

    out_bin.parent.mkdir(parents=True, exist_ok=True)
    out_bin.write_bytes(bytes(buf))
    return {
        "n_banks": n_banks,
        "n_pad": n_pad,
        "bytes": len(buf),
        "sha256": sha256_file(out_bin),
        "r0_overnight": r0_overnight,
        "r0_contract": r0_contract,
        "r0_base_tau": r0_base_tau,
        "total_assets_usd_m": sum(b["ASSET"] for b in banks),
        "total_t1_usd_m": sum(b["T1"] for b in banks),
    }


def download_all() -> None:
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"[fetch] Downloading FDIC BankFind Call Report snapshot REPDTE={REPDTE} ...")
    all_rows: list[dict] = []
    offset = 0
    limit = 1000
    total_reported = None
    fields_param = ",".join(FDIC_FIELDS)
    while True:
        params = urllib.parse.urlencode(
            {
                "filters": f"REPDTE:{REPDTE}",
                "fields": fields_param,
                "sort_by": "CERT",
                "sort_order": "ASC",
                "limit": str(limit),
                "offset": str(offset),
                "format": "json",
            }
        )
        url = f"{FDIC_API_BASE}?{params}"
        req = urllib.request.Request(url, headers={"User-Agent": "irrbb-silicon/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            payload = json.loads(resp.read().decode("utf-8"))
        if total_reported is None:
            total_reported = int(payload["meta"]["total"])
        batch = [item["data"] for item in payload.get("data", [])]
        if not batch:
            break
        all_rows.extend(batch)
        offset += len(batch)
        if offset >= total_reported:
            break

    if len(all_rows) != total_reported or total_reported < 4000:
        raise RuntimeError(f"Unexpected FDIC row count: got {len(all_rows)} vs meta.total={total_reported}")

    # Deterministic write sorted by CERT integer
    all_rows.sort(key=lambda r: int(r["CERT"]))
    kept_rows = [r for r in all_rows if (r.get("ASSET") or 0) > 0 and (r.get("RBCT1J") or 0) > 0]
    excluded_rows = len(all_rows) - len(kept_rows)

    with FDIC_CSV_PATH.open("w", encoding="utf-8", newline="\n") as f:
        writer = csv.DictWriter(f, fieldnames=FDIC_FIELDS, lineterminator="\n")
        writer.writeheader()
        for r in kept_rows:
            writer.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in FDIC_FIELDS})
    print(
        f"[fetch] Saved {len(kept_rows)} FDIC institutions (excluded {excluded_rows} with ASSET<=0 or RBCT1J<=0) -> {FDIC_CSV_PATH.name}"
    )

    print(f"[fetch] Downloading Federal Reserve GSW yield curve CSV ({FED_GSW_URL}) ...")
    req_gsw = urllib.request.Request(FED_GSW_URL, headers={"User-Agent": "irrbb-silicon/1.0"})
    raw_gsw = urllib.request.urlopen(req_gsw, timeout=30).read().decode("utf-8", errors="replace")
    raw_gsw_sha256 = hashlib.sha256(raw_gsw.encode("utf-8")).hexdigest()

    lines = raw_gsw.splitlines()
    hdr_idx = None
    for idx, ln in enumerate(lines[:30]):
        if ln.startswith("Date,"):
            hdr_idx = idx
            break
    if hdr_idx is None:
        raise RuntimeError("Could not find Date header in Fed GSW CSV")

    header_cols = lines[hdr_idx].split(",")
    rows_2026 = [lines[hdr_idx]]
    target_rec: dict[str, str] | None = None
    for ln in lines[hdr_idx + 1 :]:
        if ln.startswith("2026-"):
            rows_2026.append(ln)
            parts = ln.split(",")
            rec = dict(zip(header_cols, parts))
            if rec["Date"] <= GSW_TARGET_DATE and rec.get("BETA0", "NA") not in ("", "NA"):
                target_rec = rec

    if target_rec is None:
        raise RuntimeError(f"Could not find valid GSW curve on or before {GSW_TARGET_DATE}")

    GSW_2026_CSV_PATH.write_text("\n".join(rows_2026) + "\n", encoding="utf-8")

    b0 = float(target_rec["BETA0"])
    b1 = float(target_rec["BETA1"])
    b2 = float(target_rec["BETA2"])
    b3 = float(target_rec["BETA3"])
    t1 = float(target_rec["TAU1"])
    t2 = float(target_rec["TAU2"])

    curve_obj = {
        "source": "Board of Governors of the Federal Reserve System — Gurkaynak, Sack, and Wright (2007) Treasury Yield Curve",
        "source_url": FED_GSW_URL,
        "raw_csv_sha256": raw_gsw_sha256,
        "curve_date": target_rec["Date"],
        "target_quarter_end": GSW_TARGET_DATE,
        "BETA0": b0,
        "BETA1": b1,
        "BETA2": b2,
        "BETA3": b3,
        "TAU1": t1,
        "TAU2": t2,
        "SVENY01_pct": float(target_rec["SVENY01"]),
        "SVENY02_pct": float(target_rec["SVENY02"]),
        "SVENY05_pct": float(target_rec["SVENY05"]),
        "SVENY10_pct": float(target_rec["SVENY10"]),
        "SVENY20_pct": float(target_rec["SVENY20"]),
        "r0_overnight_dec": gsw_zero_rate(0.0, b0, b1, b2, b3, t1, t2),
        "r0_contract_dec": {
            str(t): gsw_zero_rate(t, b0, b1, b2, b3, t1, t2) for t in T_CONTRACT
        },
    }
    GSW_CURVE_JSON_PATH.write_text(json.dumps(curve_obj, indent=2) + "\n", encoding="utf-8")
    print(
        f"[fetch] Extracted Fed GSW curve for {curve_obj['curve_date']} "
        f"(1Y={curve_obj['SVENY01_pct']:.2f}%, 2Y={curve_obj['SVENY02_pct']:.2f}%, "
        f"5Y={curve_obj['SVENY05_pct']:.2f}%, 10Y={curve_obj['SVENY10_pct']:.2f}%, 20Y={curve_obj['SVENY20_pct']:.2f}%)"
    )

    bin_info = build_input_binary(FDIC_CSV_PATH, GSW_CURVE_JSON_PATH, INPUT_BIN_PATH)
    print(
        f"[fetch] Built {INPUT_BIN_PATH.name}: {bin_info['n_banks']} banks (n_pad={bin_info['n_pad']}), "
        f"{bin_info['bytes']:,} bytes, total assets=${bin_info['total_assets_usd_m']/1e6:.2f}T, "
        f"total Tier 1=${bin_info['total_t1_usd_m']/1e6:.2f}T"
    )

    manifest = {
        "schema_version": 1,
        "fetched_utc": dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "fdic_repdte": REPDTE,
        "fdic_total_api_rows": total_reported,
        "fdic_valid_banks": len(kept_rows),
        "fdic_excluded_rows": excluded_rows,
        "gsw_curve_date": curve_obj["curve_date"],
        "basel_srp31_vintage": "2026-01-01 (BCBS d578 July 2024 USD shocks: Parallel +/-200bp, Short +/-300bp, Long 225bp)",
        "sources": {
            "fdic_bankfind_financials": f"{FDIC_API_BASE}?filters=REPDTE:{REPDTE}",
            "federal_reserve_gsw": FED_GSW_URL,
            "federal_reserve_gsw_raw_sha256": raw_gsw_sha256,
        },
        "files": {
            "data/fdic_call_2026q3.csv": {
                "bytes": FDIC_CSV_PATH.stat().st_size,
                "sha256": sha256_file(FDIC_CSV_PATH),
                "tracked_in_git": True,
            },
            "data/fed_gsw_2026.csv": {
                "bytes": GSW_2026_CSV_PATH.stat().st_size,
                "sha256": sha256_file(GSW_2026_CSV_PATH),
                "tracked_in_git": True,
            },
            "data/fed_gsw_2026q3.json": {
                "bytes": GSW_CURVE_JSON_PATH.stat().st_size,
                "sha256": sha256_file(GSW_CURVE_JSON_PATH),
                "tracked_in_git": True,
            },
            "data/irrbb_input.bin": {
                "bytes": INPUT_BIN_PATH.stat().st_size,
                "sha256": bin_info["sha256"],
                "tracked_in_git": False,
                "rebuilt_by": "scripts/fetch_data.py --build-input",
            },
        },
    }
    MANIFEST_PATH.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"[fetch] Wrote immutable manifest -> {MANIFEST_PATH}")


def verify_manifest(require_input_bin: bool = True) -> None:
    """Fail-closed SHA-256 verification against data/manifest.json."""
    if not MANIFEST_PATH.exists():
        raise SystemExit(f"FAIL: manifest missing: {MANIFEST_PATH}")
    raw = MANIFEST_PATH.read_text(encoding="utf-8").strip()
    if not raw:
        raise SystemExit(f"FAIL: manifest empty: {MANIFEST_PATH}")
    manifest = json.loads(raw)
    files = manifest.get("files")
    if not isinstance(files, dict) or len(files) == 0:
        raise SystemExit("FAIL: manifest has empty or invalid 'files' mapping")

    checked = 0
    for rel_path, meta in files.items():
        if not require_input_bin and rel_path == "data/irrbb_input.bin":
            continue
        p = ROOT / rel_path
        if not p.exists():
            raise SystemExit(f"FAIL: pinned file missing: {rel_path}")
        actual_bytes = p.stat().st_size
        actual_sha = sha256_file(p)
        exp_bytes = int(meta["bytes"])
        exp_sha = str(meta["sha256"])
        if actual_bytes != exp_bytes:
            raise SystemExit(f"FAIL: byte-size mismatch on {rel_path}: got {actual_bytes}, expected {exp_bytes}")
        if actual_sha != exp_sha:
            raise SystemExit(f"FAIL: SHA-256 mismatch on {rel_path}: got {actual_sha}, expected {exp_sha}")
        checked += 1
        print(f"  OK {rel_path} ({actual_bytes:,} B, sha256={actual_sha[:16]}...)")
    print(f"[verify] PASS ({checked} pinned files verified against data/manifest.json)")


def main() -> None:
    parser = argparse.ArgumentParser(description="FDIC Q3 2026 + Fed GSW data fetcher and verifier.")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--verify", action="store_true", help="Read-only SHA-256 verification (default)")
    mode.add_argument("--download", action="store_true", help="Download live FDIC + Fed GSW primary data")
    mode.add_argument("--build-input", action="store_true", help="Rebuild data/irrbb_input.bin offline and verify")
    args = parser.parse_args()

    if args.download:
        download_all()
        verify_manifest(require_input_bin=True)
    elif args.build_input:
        verify_manifest(require_input_bin=False)
        build_input_binary(FDIC_CSV_PATH, GSW_CURVE_JSON_PATH, INPUT_BIN_PATH)
        verify_manifest(require_input_bin=True)
    else:
        verify_manifest(require_input_bin=True)


if __name__ == "__main__":
    main()
