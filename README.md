# irrbb-silicon

![irrbb-silicon hero banner](assets/header.jpg)

**Raw Apple Silicon ARM64 + NEON Mach-O kernel for US Banking Sector Asset-Liability Management (ALM) and 2026 Basel SRP31 Interest Rate Risk in the Banking Book (IRRBB).**

`dist/irrbb_arm64` is a **16,632-byte**, zero-dependency standalone macOS ARM64 Mach-O executable emitted directly from pure-Python AArch64+NEON machine-code bytes (`silicon/build_irrbb.py`) — **zero `clang`, zero `as`, zero `ld`, zero `codesign`, zero `libc`, zero `libm`**. It evaluates **879,002 bank-scenario ALM valuations** across **all 4,267 active FDIC-insured US commercial banks and savings institutions** (Q3 2026 Call Reports, **$26.68T** in assets, **$2.32T** in Tier 1 capital) in **0.269 ms** on a single Apple M5 Max core (**3.27 billion bank-scenario valuations/sec**), matching an independent `numpy`/`scipy` cash-flow oracle to **`4.81e-13`** maximum relative error.

> **US Regulatory Disclosure:** Effective **1 January 2026** (BCBS d578, July 2024 recalibration), the Basel Committee on Banking Supervision updated the standardized SRP31 USD interest-rate shocks: **Parallel ±200 bp**, **Short ±300 bp**, and **Long 225 bp** (increased from 150 bp). The **United States (Federal Reserve, OCC, FDIC) has not formally adopted the Basel SRP31 standardized outlier threshold (`|ΔEVE| > 15% Tier 1`)** as a binding Pillar 1 rule; US banks and supervisors use it as an industry benchmark alongside interagency IRRBB guidance. All balance-sheet figures below are an **unhedged on-balance-sheet research proxy** constructed from public Call Report maturity buckets, **not** bank-reported internal EVE disclosures.

---

## Live Q3 2026 US Banking Sector Findings

All results below are generated directly from primary-source **FDIC BankFind Q3 2026 Call Reports (`REPDTE=20260930`, 4,267 valid institutions)** discounted against the live **Federal Reserve Gurkaynak-Sack-Wright (GSW) Treasury zero-coupon curve on `2026-09-30`** (`1Y = 4.56%`, `2Y = 4.84%`, `5Y = 5.04%`, `10Y = 5.28%`, `20Y = 5.74%`), verified and archived in [data/benchmark_results.json](data/benchmark_results.json).

### 1. 2026-01-01 Basel SRP31 6-Shock Suite (Baseline NMD: τ = 3.0y, β = 0.50, Floor = -1.0%)

| # | 2026 Basel SRP31 USD Scenario | Sector ΔEVE ($B) | Sector ΔEVE (% Tier 1) | Outlier Banks (`ΔEVE < -15% T1`) | Share of Banks | Sector 12m ΔNII ($B) |
|---|---|---:|---:|---:|---:|---:|
| 0 | **Parallel Up (+200 bp)** | `-675.61` | `-29.07%` | `3,158` | `74.01%` | `+8.22` |
| 1 | **Parallel Down (-200 bp)** | `+975.00` | `+41.96%` | `18` | `0.42%` | `-8.22` |
| 2 | **Steepener (-195 / +202.5 bp)** | **`-921.32`** | **`-39.65%`** | `3,142` | `73.63%` | `-1.07` |
| 3 | **Flattener (+240 / -135 bp)** | `+835.69` | `+35.96%` | `0` | `0.00%` | `+3.31` |
| 4 | **Short Up (+300 bp)** | `+173.22` | `+7.45%` | `0` | `0.00%` | `+7.08` |
| 5 | **Short Down (-300 bp)** | `-182.83` | `-7.87%` | `38` | `0.89%` | `-7.08` |
| — | **Worst Across All 6 Shocks** | **`-942.09`** | **`-40.54%`** | **`3,311`** | **`77.60%`** | — |

- **Key 2026 Regulatory Insight — Steepener Beats Parallel Up:** Because BCBS d578 raised the USD long-rate shock from `150 bp` to **`225 bp`** effective `2026-01-01`, the **Steepener** (`-195 bp` short / `+202.5 bp` long) becomes the single most severe sector-wide EVE shock (**`-$921.32B`**, or **`-39.65%` of sector Tier 1**), exceeding Parallel Up (`-$675.61B`, `-29.07%` Tier 1) by `$245.71B`. Long-dated fixed-rate loans and securities (`5–15y` and `>15y`) suffer the `+202.5 bp` long-end spike simultaneously as short-to-belly rates fall, stripping away the liability-side franchise offset of core deposits.
- **Sector Distribution:** Median bank asset modified duration is **`3.29 yr`**, median liability duration is **`1.47 yr`**, median duration gap is **`1.92 yr`**, median worst-case `ΔEVE / Tier 1` is **`-29.20%`**, and the 10th-percentile tail bank stands at **`-69.86%`** (unhedged gross balance-sheet proxy). Across all 6 shocks, **`3,311 / 4,267` banks (`77.60%`, representing `$24.91T` or `93.36%` of sector assets)** breach `-15% Tier 1` adversely (`3,464` or `81.18%` breach `|ΔEVE| > 15% Tier 1`).

### 2. Behavioral Deposit-Beta & NMD Core-Maturity Sweep (5 × 5 = 25 Regimes × 6 Shocks × 4,267 Banks)

Sweeping core Non-Maturity Deposit (NMD) behavioral maturity $\tau \in \{0, 1, 2, 3, 5\}\text{ yr}$ and interest-bearing deposit pass-through beta $\beta \in \{0.20, 0.35, 0.50, 0.65, 0.80\}$ demonstrates how behavioral deposit assumptions dominate both EVE and 12-month NII (as witnessed during the March 2023 regional banking stress):

| Core NMD Maturity ($\tau$) | $\beta = 0.20$ Outliers (`ΔEVE %T1`) | $\beta = 0.35$ Outliers (`ΔEVE %T1`) | $\beta = 0.50$ Outliers (`ΔEVE %T1`) | $\beta = 0.65$ Outliers (`ΔEVE %T1`) | $\beta = 0.80$ Outliers (`ΔEVE %T1`) |
|---|---:|---:|---:|---:|---:|
| **$\tau = 0.0\text{ y}$** (runnable) | `3,957` (`92.7%`, `-54.2%`) | `3,957` (`92.7%`, `-54.2%`) | `3,957` (`92.7%`, `-54.2%`) | `3,957` (`92.7%`, `-54.2%`) | `3,957` (`92.7%`, `-54.2%`) |
| **$\tau = 1.0\text{ y}$** | `3,767` (`88.3%`, `-49.1%`) | `3,791` (`88.8%`, `-48.6%`) | `3,808` (`89.2%`, `-48.2%`) | `3,833` (`89.8%`, `-48.2%`) | `3,868` (`90.7%`, `-49.0%`) |
| **$\tau = 2.0\text{ y}$** | `3,553` (`83.3%`, `-46.8%`) | `3,573` (`83.7%`, `-46.1%`) | `3,619` (`84.8%`, `-45.7%`) | `3,676` (`86.2%`, `-45.5%`) | `3,731` (`87.4%`, `-45.7%`) |
| **$\tau = 3.0\text{ y}$** (baseline) | `3,193` (`74.8%`, `-40.2%`) | `3,236` (`75.8%`, `-40.3%`) | **`3,311` (`77.6%`, `-40.5%`)** | `3,428` (`80.3%`, `-41.1%`) | `3,559` (`83.4%`, `-42.1%`) |
| **$\tau = 5.0\text{ y}$** (sticky core) | `2,279` (`53.4%`, `-26.5%`) | `2,382` (`55.8%`, `-26.3%`) | `2,599` (`60.9%`, `-27.3%`) | `2,884` (`67.6%`, `-30.0%`) | `3,163` (`74.1%`, `-33.7%`) |
| **Parallel +200 bp 12m ΔNII ($B)** | **`+$90.69B`** | **`+$49.45B`** | **`+$8.22B`** | **`-$33.02B`** | **`-$74.26B`** |

Moving from runnable deposits ($\tau = 0\text{ y}$) to sticky 5-year core deposits ($\tau = 5\text{ y}, \beta = 0.20$) cuts the sector's worst-case EVE loss by more than half (`-$1,258.84B` to `-$615.31B`) and lowers outlier bank share from `92.7%` to `53.4%`. Meanwhile, raising deposit pass-through $\beta$ from `0.20` to `0.80` flips sector-wide 12-month Parallel-Up ΔNII by **`$164.95B`** — from **`+$90.69B`** to **`-$74.26B`**.

### 3. Top 10 US Banks by Total Assets (Q3 2026 Unhedged Call Report Proxy, τ = 3y, β = 0.50)

| CERT | Institution | Assets ($B) | Tier 1 ($B) | Dur A (yr) | Dur L (yr) | Dur Gap (yr) | Par +200 ΔEVE ($B) | Steepener ΔEVE ($B) | Worst ΔEVE (% T1) | Par +200 ΔNII ($B) |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `628` | JPMORGAN CHASE BANK NA | `4,174.63` | `296.41` | `2.51` | `1.48` | `0.92` | `-45.28` | `-88.59` | `-29.89%` | `+2.38` |
| `3510` | BANK OF AMERICA NA | `2,657.39` | `183.95` | `4.27` | `1.62` | `2.69` | `-103.62` | `-124.88` | `-67.89%` | `-4.69` |
| `7213` | CITIBANK NATIONAL ASSN | `2,018.87` | `153.68` | `2.15` | `1.46` | `0.66` | `-15.48` | `-40.56` | `-26.39%` | `+3.75` |
| `3511` | WELLS FARGO BANK NA | `1,914.65` | `143.44` | `4.28` | `1.62` | `2.70` | `-74.08` | `-105.44` | `-73.51%` | `+2.09` |
| `33124` | GOLDMAN SACHS BANK USA | `789.72` | `54.54` | `1.81` | `1.20` | `0.47` | `-3.95` | `-11.29` | `-20.69%` | `+0.79` |
| `6548` | U S BANK NATIONAL ASSN | `685.33` | `64.00` | `4.45` | `1.55` | `2.98` | `-30.47` | `-39.49` | `-61.71%` | `+0.21` |
| `4297` | CAPITAL ONE NATIONAL ASSN | `661.46` | `65.49` | `2.36` | `1.41` | `1.10` | `-10.77` | `-16.40` | `-25.04%` | `+1.80` |
| `6384` | PNC BANK NATIONAL ASSN | `622.20` | `54.22` | `3.77` | `1.56` | `2.29` | `-21.38` | `-26.48` | `-48.85%` | `-0.22` |
| `9846` | TRUIST BANK | `546.61` | `51.39` | `4.21` | `1.64` | `2.64` | `-20.78` | `-28.46` | `-55.38%` | `+0.56` |
| `32992` | MORGAN STANLEY BANK NA | `430.13` | `42.12` | `1.43` | `1.36` | `0.05` | `+0.35` | `-4.64` | `-11.02%` | `+1.38` |

---

## Performance Benchmarks & Binary Receipts

Measured via interleaved 30-rep rounds (5 warmup + 30 rotating-order reps) on **Apple M5 Max (18-core, 36 GB RAM, macOS 27.3.1, Apple clang 21.0.0)**, recording live hardware `CNTFRQ_EL0` per binary (note: XNU exposes `24 MHz` to `LC_BUILD_VERSION 14.0` raw Mach-O and `1 GHz` virtualized `CNTFRQ_EL0` to clang-linked binaries; overflow-safe `(ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq` converts every binary identically).

![irrbb-silicon benchmark and ALM analysis](assets/irrbb_benchmark.png)

| Implementation | Binary Size | `CNTFRQ_EL0` | Median Compute | p10 – p90 | Speedup vs Baseline | Max Rel Err vs SciPy |
|---|---:|---:|---:|---:|---:|---:|
| **Raw ARM64+NEON (`dist/irrbb_arm64`)** | **`16,632 B`** | `24,000,000 Hz` | **`0.269 ms`** | `0.262 – 0.276 ms` | **`1.00×`** | **`4.81e-13`** |
| **Matched NEON-C (`clang -O3 -mcpu=native`, `<arm_neon.h>`, `restrict`)** | `33,920 B` | `1,000,000,000 Hz` | `0.282 ms` | `0.273 – 0.289 ms` | **`1.05×` faster** | `6.66e-13` |
| **Matched Scalar-C (`clang -O3 -mcpu=native -fno-*-vectorize`)** | `33,920 B` | `1,000,000,000 Hz` | `0.664 ms` | `0.641 – 0.687 ms` | **`2.47×` faster** | `6.66e-13` |
| **Independent Python (`NumPy` + `SciPy`)** | — | `1,000,000,000 Hz` | `1.689 ms` | `1.652 – 1.804 ms` | **`6.28×` faster** | `0.0` (reference) |

- **Workload per run:** `4,267` banks × (`6` Basel SRP31 shocks + `50` custom parallel/twist stress shocks + `25 × 6` behavioral NMD sweep cells) = **`879,002` bank-scenario valuations** + baseline EVE, Macaulay/Modified Duration, Duration Gap, Convexity, and 12-month ΔNII.
- **ARM64+NEON kernel audit (`otool -tvj dist/irrbb_arm64`):** `1,564` instructions (`6,256 B` code, `384 B` rodata), **`316` genuine 128-bit NEON `.2d` FP64/int64 instructions** (`22` `movi.2d #0`, `0` `eor.16b` stalls, `19` post-index `ldp q, q`, `9` `sub.2d` vector outlier accumulators) + **`14` NEON `.16b` instructions**, **`0` `x18` references**, **`0` SP/XZR misuse**, **`nm -u` empty**, **`codesign -vvv` valid**.
- **Binary SHA-256 (`dist/irrbb_arm64`):** `be32c2f7143ebd7e7efb94b366d38c381183bd98a8db35ecc674b5de3264bf04`

### Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Verified Value |
|---|---|
| `arm64_ms` | `0.2687 ms` (median of 30 interleaved reps; p10–p90: `0.2617 – 0.2755 ms`, `CNTFRQ_EL0 = 24 MHz`) |
| `fair_c_ms` | `0.2818 ms` (median of 30 interleaved reps; p10–p90: `0.2728 – 0.2887 ms`, `clang -O3 -mcpu=native` + `<arm_neon.h>` + `restrict`) |
| `live_ratio` | **`1.05×`** (`0.281792 / 0.268708 = 1.0487×`; confirmation 30-rep check: `1.0404×`) |
| `prior_ratio` | `0.97×` (`0.271 ms / 0.279 ms` prior to symmetric microarchitectural audit) |
| `handicap_fixed` | **ARM64:** replaced 22 `eor.16b v,v,v` non-zeroing stalls with `movi.2d #0`, upgraded 4-bank hot loops to post-index `ldp q,q` + NEON `sub.2d` vector outlier accumulators (removing inner-loop `umov` FP→GPR stalls), hoisted K2B invariants & deleted dead `zero_q`. **C-SIMD (symmetric):** added `restrict` qualifiers, `vsubq_u64` vector outlier counters, and matched 2×-unrolled K3 behavioral sweep. |
| `c_ffast_math_check` | **PASS** — `0` occurrences of `-ffast-math` / `-Ofast`; strict IEEE-754 FP64 verified (`max_rel = 4.81e-13` ARM64, `6.66e-13` NEON-C vs SciPy oracle) |
| `verdict` | **PASS — ARM64+NEON beats matched strict-IEEE-754 NEON-C (`1.05×`, flipped from `0.97×` prior) with `16,632 B` zero-libc binary & 100% `scripts/verify.sh` PASS** |

---

## Mathematical Specification

1. **Baseline Discount Curve:** Exact Gurkaynak-Sack-Wright (2007) continuously compounded Treasury zero yield $r_0(t)$ evaluated from Federal Reserve `feds200628.csv` (`2026-09-30` NSS parameters: $\beta_0, \beta_1, \beta_2, \beta_3, \tau_1, \tau_2$) at contractual repricing bucket midpoints $t_k \in \{0.125, 0.625, 2.0, 4.0, 10.0, 20.0\}\text{ yr}$ and behavioral NMD maturities $\tau_j \in \{0, 1, 2, 3, 5\}\text{ yr}$.
2. **2026 Basel SRP31 Shocked Curves:** With $S_{\text{short}}(t) = e^{-t/4}$, $S_{\text{long}}(t) = 1 - e^{-t/4}$, $\overline{R}_{\text{par}} = 200\text{ bp}$, $\overline{R}_{\text{short}} = 300\text{ bp}$, and $\overline{R}_{\text{long}} = 225\text{ bp}$, post-shock rates are floored at $r_s(t) = \max(r_{\text{floor}},\, r_0(t) + \Delta R_s(t))$.
3. **Par-Coupon Cash-Flow Valuation & Exact Analytical Duration/Convexity:**
   - Each contractual bucket $k \in \{0..5\}$ with book value $P_k$ at par coupon $r_0(t_k)$ has exact price delta under shock $\Delta r_s = r_s - r_0$:
     $$\Delta p_{s,k} = -\Delta r_s(t_k)\, t_k\, \phi(r_s(t_k) t_k), \qquad \phi(x) = \frac{1 - e^{-x}}{x}$$
     with exact degree-3 Taylor fallback when $|x| < 10^{-7}$ (handling `rate_floor = 0.0%` cleanly without cancellation), analytical modified duration $D_{\text{mod},k} = t_k \phi(r_0 t_k)$, and analytical convexity $C_k = 2 t_k^2 \frac{1 - (1 + r_0 t_k)e^{-r_0 t_k}}{(r_0 t_k)^2}$.
   - Non-interest-bearing NMDs (`DEPNI`) carry $0\%$ coupon (capturing deposit franchise value): $\text{PV}_0 = D^{\text{nib}} e^{-r_0(\tau)\tau}$, $\Delta\text{EVE}_{\text{nib}}^{(s)} = D^{\text{nib}}(e^{-r_0(\tau)\tau} - e^{-r_s(\tau)\tau})$.
   - Interest-bearing NMDs split into $(1 - \beta)$ core par liability at maturity $\tau$ and $\beta$ overnight rate-sensitive liability.
4. **12-Month Net Interest Income ($\Delta\text{NII}_{12\text{m}}$):**
   $$\Delta\text{NII}_i^{(s)} = 0.875\,(A_{i,0} - L_{i,0})\,\Delta r_s(0.125) + 0.375\,(A_{i,1} - L_{i,1})\,\Delta r_s(0.625) - \beta\, D_i^{\text{ib}}\, \Delta r_s(0^+)$$
5. **Pure-ARM64 Transcendentals:** `_exp_f64` uses 33-bit-mantissa Cody-Waite range reduction + degree-11 Horner Taylor polynomial in `fmadd.d` + IEEE-754 exponent scaling (`< 1 ULP`, zero `libm`).

---

## Hardened Safety & Verification Gates

`dist/irrbb_arm64`, `build/irrbb_c_simd`, and `build/irrbb_c_scalar` enforce identical deterministic exit codes tested across every edge case in [tests/test_irrbb.py](tests/test_irrbb.py):

| Exit Code | Condition Enforced |
|---:|---|
| `0` | Success (output binary written via partial-write-safe loop, live telemetry printed) |
| `1` | Invalid CLI argument count (`argc != 3`) |
| `2` | Input file missing, unreadable, truncated (`< 1,152 B`), or `mmap` failure |
| `3` | Invalid magic/version, out-of-range dimensions (`N == 0` or `N > 1,000,000`), bad padding, or file length mismatch |
| `4` | Non-finite IEEE-754 float (`qNaN`, `sNaN`, `+Inf`, `-Inf` via exponent mask `0x7FF`) or invalid domain (`T1 <= 0`, `ASSET < 0`, `tau < 0`, `beta ∉ [0, 1]`, `thresh <= 0`) |
| `5` | Input == Output file aliasing detected via `(st_dev, st_ino)` comparison (`fstat64` / `stat64`) **before** `O_TRUNC` (preserves input file intact even through symlinks) |
| `6` | Anonymous `mmap` allocation failure |
| `7` | Output file open, write, or close failure |

### Reproduce & Verify Locally

```bash
# 1. Verify pinned primary-source data (fail-closed read-only check; rebuilds binary input offline)
python3 scripts/fetch_data.py --build-input

# 2. Run the full zero-rework verification pipeline (build, compile baselines, test, benchmark, audit)
bash scripts/verify.sh
```

---

## Scope, Limitations & Where We Lose

1. **Coarse Call Report Repricing Buckets vs. Internal CUSIP Cash Flows:** FDIC Call Report schedules (`RC-B`, `RC-C`, `RC-E`, `RC-M`) aggregate heterogeneous loans and securities into six broad maturity/repricing bands (`<=3m`, `3–12m`, `1–3y`, `3–5y`, `5–15y`, `>15y`). A 30-year amortizing mortgage with a 7–8 year weighted-average life is reported in the `>15y` final-maturity bucket unless floating-rate, which overstates asset duration compared to bank-internal loan-level cash-flow engines.
2. **Unhedged On-Balance-Sheet Proxy (No Off-Balance-Sheet Derivatives):** Large US banks (GSIBs and super-regionals) actively hedge fixed-rate asset duration with pay-fixed / receive-floating interest-rate swaps, swaptions, and futures reported on Schedule `RC-L`. Because `RC-L` reports notional amounts without pay/receive direction or remaining swap tenor per hedging relationship, this engine intentionally models **unhedged on-balance-sheet IRRBB** — which is why unhedged outlier rates (`77.6%` at baseline) are far higher than banks' post-hedge supervisory disclosures.
3. **No Mortgage Prepayment Optionality (Negative Convexity):** Fixed-rate agency MBS and 1–4 family residential mortgages embed homeowner refinancing options (negative convexity when rates drop). Our par-coupon analytical valuation captures positive fixed-income convexity without option-adjusted spread (OAS) / stochastic prepayment models (e.g. CPR/PSA S-curves).
4. **Uniform Sector-Wide Behavioral NMD Assumptions:** In practice, deposit beta and core NMD maturity vary sharply by institution type (retail community branch networks vs. uninsured corporate/VC treasury deposits, e.g., SVB in 2023). Our 5 × 5 `(tau, beta)` sweep maps this sensitivity across the sector rather than estimating bank-specific historical deposit betas from multi-year panels.
5. **2026 Basel Shock Vintage vs. US Supervisory Adoption:** We implement the updated `2026-01-01` Basel SRP31 USD shocks (BCBS d578, with Long shock raised from `150 bp` to `225 bp`) and the `15% Tier 1` EVE outlier test. US federal banking agencies have not formally adopted SRP31 as a binding Pillar 1 capital rule.
6. **Where Raw ARM64+NEON Loses to Compiled C / Higher-Level Toolchains:**
   - **Narrow margin vs. matched NEON-C (`0.269 ms` vs `0.282 ms`, `1.05×`):** On memory-bandwidth-heavy L2-streaming valuation loops (`~23.9 MB` streamed across the 50 stress scenarios and 25 behavioral sweep cells at `~125 GB/s`), Apple LLVM (`-O3 -mcpu=native` with `<arm_neon.h>` and `restrict`) operates near the same hardware L2 ceiling; after removing ARM64's `eor.16b` and `umov` stalls, the hand-emitted kernel edges matched strict-IEEE-754 NEON-C by ~5%, while its main engineering advantage remains the zero-toolchain `16.6 KB` standalone Mach-O footprint (zero `clang`/`ld`/`libc`/`libm`) and deterministic binary emission.
   - **Wall-clock floor:** At `0.269 ms` kernel compute time, macOS `posix_spawn` + Mach-O load + disk write (`~2.49 ms` wall-clock) dominates single-shot CLI invocations by ~9×. For interactive multi-thousand-scenario sweeps, linking as a persistent service or batching scenarios inside one invocation is strictly superior.
   - **Portability & Maintainability:** `dist/irrbb_arm64` runs exclusively on macOS Apple Silicon (`arm64` Darwin XNU). Cross-platform deployments (Linux x86_64/arm64, Windows) should use the matched portable C implementation in [baselines/c/irrbb_c_simd.c](baselines/c/irrbb_c_simd.c).

---

## Repository Layout

```text
irrbb-silicon/
├── assets/
│   ├── header.jpg                 # Hero artwork generated from benchmark_results.json
│   └── irrbb_benchmark.png        # 4-panel dark-mode benchmark & ALM analytical figure
├── baselines/
│   ├── c/
│   │   ├── irrbb_c.c              # Matched Scalar-C baseline (-O3 -mcpu=native -fno-*-vectorize)
│   │   └── irrbb_c_simd.c         # Matched NEON-C baseline (<arm_neon.h>, -O3 -mcpu=native)
│   └── python/
│       └── oracle.py              # Independent NumPy/SciPy ALM reference oracle
├── data/
│   ├── benchmark_results.json     # Verified interleaved timings, SHA-256 receipts & sector stats
│   ├── fdic_call_2026q3.csv       # Primary-source FDIC Q3 2026 Call Report data (4,267 US banks)
│   ├── fed_gsw_2026.csv           # Primary-source Federal Reserve GSW 2026 Treasury curve slice
│   ├── fed_gsw_2026q3.json        # Extracted 2026-09-30 GSW NSS parameters & zero yields
│   └── manifest.json              # Immutable SHA-256 manifest pinning all primary & derived files
├── dist/
│   └── irrbb_arm64                # Signed 16,632 B raw ARM64+NEON Mach-O executable (zero libc)
├── scripts/
│   ├── benchmark.py               # Interleaved 30-rep benchmark runner with per-binary CNTFRQ_EL0
│   ├── fetch_data.py              # Fail-closed data verifier (default read-only) & FDIC/Fed fetcher
│   ├── generate_assets.py         # Data-driven chart & hero banner generator
│   └── verify.sh                  # Full standalone local CI & gate verification script
├── silicon/
│   ├── arm64.py                   # Pure-Python AArch64 + NEON .2d machine-code encoder
│   ├── build_irrbb.py             # Raw ARM64+NEON IRRBB kernel builder
│   └── macho.py                   # Raw macOS ARM64 Mach-O emitter with inline SHA-256 codesig
└── tests/
    └── test_irrbb.py              # Binary audit, <1e-12 parity, Taylor check & exact exit-code suite
```

## License

MIT License — Copyright (c) 2026 Md Deluair Hossen.
