#!/usr/bin/env python3
"""Raw Apple Silicon ARM64+NEON Mach-O builder for US Banking Sector Basel SRP31 (2026) IRRBB.

Emits `dist/irrbb_arm64` directly from pure-Python AArch64+NEON machine-code bytes:
  - Zero clang, zero as, zero ld, zero codesign, zero libc/libm imports
  - Direct XNU syscalls (`svc #0x80`): exit, open, close, write, mmap, stat64, fstat64
  - Strict finiteness guard rejecting NaN & +/-Inf (IEEE-754 exponent mask 0x7FF)
  - Overflow-checked header & mmap sizes, (st_dev, st_ino) input==output aliasing guard
  - High-precision pure-ARM64 Cody-Waite FP64 exp(x), phi(x)=(1-exp(-x))/x, convexity
  - Vectorized 128-bit NEON `.2d` valuation kernels for:
      1) Baseline EVE, Modified Duration, Duration Gap, Convexity (~4,267 banks)
      2) 2026 Basel SRP31 6-shock suite + 50-scenario stress grid (~239,000 valuations)
      3) 12-Month Net Interest Income (dNII) + Tier-1 15% outlier tests
      4) 5x5 Behavioral (tau_NMD, deposit_beta) sweep across all 6 Basel shocks (~640,000 valuations)
  - Hardware CNTFRQ_EL0 + CNTVCT_EL0 timing with overflow-safe ns conversion
"""

from __future__ import annotations

import math
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from silicon.arm64 import FP, LR, SP, Arm64Asm
from silicon.macho import emit_macho_arm64

# macOS arm64 XNU BSD syscall numbers
SYS_EXIT = 1
SYS_WRITE = 4
SYS_OPEN = 5
SYS_CLOSE = 6
SYS_MMAP = 197
SYS_STAT64 = 338
SYS_FSTAT64 = 339

PROT_READ = 1
PROT_WRITE = 2
MAP_PRIVATE = 0x0002
MAP_ANON = 0x1000
O_WRONLY_CREAT_TRUNC = 0x601
FILE_MODE_644 = 0o644

# Scratchpad scalar offsets (relative to x21 = scr_ptr)
SCR_DP_CONTRACT = 0  # 56 * 6 * 8 = 2688
SCR_DP_NIB_BASE = 2688  # 56 * 8 = 448
SCR_DP_IB_BASE = 3136  # 56 * 8 = 448
SCR_DR_EFF_B0 = 3584  # 6 * 8 = 48
SCR_DR_EFF_B1 = 3632  # 6 * 8 = 48
SCR_DR_EFF_BON = 3680  # 6 * 8 = 48
SCR_DUR_C = 3728  # 6 * 8 = 48
SCR_CONV_C = 3776  # 6 * 8 = 48
SCR_E0_BTAU = 3824  # 8
SCR_DUR_BTAU = 3832  # 8
SCR_CONV_BTAU = 3840  # 8
SCR_G0_SUM = 3848  # 8
SCR_G1_SUM = 3856  # 8
SCR_DIB_SUM = 3864  # 8
SCR_SWEEP_DP_NIB = 3872  # 6 * 8 = 48
SCR_SWEEP_DP_PAR = 3920  # 6 * 8 = 48
SCR_SWEEP_DP_IB = 3968  # 6 * 8 = 48
SCR_CNTFRQ = 4016  # 8
SCR_T0_TICKS = 4024  # 8
SCR_T1_TICKS = 4032  # 8
SCR_THRESH_NEG = 4040  # 8
SCR_THRESH_POS = 4048  # 8
SCR_BASEL_SCALARS = 4056  # temporary 6*8=48 -> 4056..4103 -> let's place arrays at 4160!
SCR_ARRAYS_OFF = 4160  # 16-byte aligned (4160 % 16 == 0)


def emit_exit(asm: Arm64Asm, code: int) -> None:
    asm.movz(0, code)
    asm.movz(16, SYS_EXIT)
    asm.svc(0x80)


def emit_write_lit(asm: Arm64Asm, label: str, text: bytes) -> None:
    asm.add_rodata(label, text, align=4)
    asm.movz(0, 1)
    asm.adr(1, label)
    asm.mov_imm64(2, len(text))
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)


def emit_print_u64_fn(asm: Arm64Asm) -> None:
    """Print unsigned x0 in decimal to stdout. Preserves x19-x28, FP, LR."""
    asm.label("_print_u64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.sub_imm(SP, SP, 32)
    asm.mov(11, 0)
    asm.add_imm(14, SP, 31)
    asm.movz(15, 10)
    asm.label("_print_u64_loop")
    asm.udiv(6, 11, 15)
    asm.msub(7, 6, 15, 11)
    asm.add_imm(7, 7, 48)
    asm.sub_imm(14, 14, 1)
    asm.strb(7, 14, 0)
    asm.mov(11, 6)
    asm.cbnz(11, "_print_u64_loop")
    asm.add_imm(2, SP, 31)
    asm.sub(2, 2, 14)
    asm.mov(1, 14)
    asm.movz(0, 1)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.add_imm(SP, SP, 32)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_exp_f64_fn(asm: Arm64Asm) -> None:
    """Pure ARM64 Cody-Waite FP64 exp(d0) -> d0 (< 1 ULP accuracy, zero libm).

    Preserves x19-x28, d8-d15, FP, LR. Clobbers x9-x12, d0-d5.
    """
    asm.add_f64("c_exp_min", -708.0)
    asm.add_f64("c_exp_max", 709.0)
    asm.add_f64("c_inv_ln2", 1.0 / math.log(2.0))
    # Exact 33-bit-mantissa Cody-Waite split of ln(2): LN2_HI + LN2_LO == ln(2) to ~86 bits
    asm.add_u64("c_ln2_hi", 0x3FE62E42FEE00000)
    asm.add_u64("c_ln2_lo", 0x3DEA39EF35793C76)
    asm.add_f64("c_one", 1.0)
    asm.add_f64("c_zero", 0.0)
    asm.add_u64("c_pos_inf", 0x7FF0000000000000)
    # Taylor coefficients 1/k! for k=2..11 (|r| <= 0.3466 => |r|^12/12! < 6e-15 < 0.03 ULP)
    for k in range(2, 12):
        asm.add_f64(f"c_inv_fact_{k}", 1.0 / math.factorial(k))

    asm.label("_exp_f64")
    # Guard underflow: if d0 < -708.0 -> return 0.0
    asm.ldr_d_lit(1, "c_exp_min")
    asm.fcmp_d(0, 1)
    asm.b_cond("ge", "_exp_not_under")
    asm.ldr_d_lit(0, "c_zero")
    asm.ret()

    asm.label("_exp_not_under")
    # Guard overflow: if d0 > 709.0 -> return +Inf
    asm.ldr_d_lit(1, "c_exp_max")
    asm.fcmp_d(0, 1)
    asm.b_cond("le", "_exp_in_range")
    asm.ldr_d_lit(0, "c_pos_inf")
    asm.ret()

    asm.label("_exp_in_range")
    # k = round_nearest(x * INV_LN2)
    asm.ldr_d_lit(1, "c_inv_ln2")
    asm.fmul_d(2, 0, 1)
    asm.fcvtns_x_d(9, 2)  # x9 = k (signed int64)
    asm.scvtf_d_x(2, 9)  # d2 = (double)k

    # Cody-Waite split: r = (x - k*LN2_HI) - k*LN2_LO
    asm.ldr_d_lit(3, "c_ln2_hi")
    asm.fmsub_d(1, 2, 3, 0)  # d1 = x - k * LN2_HI
    asm.ldr_d_lit(3, "c_ln2_lo")
    asm.fmsub_d(1, 2, 3, 1)  # d1 = r = d1 - k * LN2_LO

    # Horner polynomial for exp(r) = 1 + r*(1 + r*(1/2 + ... + r/11!))
    asm.ldr_d_lit(0, "c_inv_fact_11")
    for k in range(10, 1, -1):
        asm.ldr_d_lit(3, f"c_inv_fact_{k}")
        asm.fmadd_d(0, 0, 1, 3)
    asm.ldr_d_lit(3, "c_one")
    asm.fmadd_d(0, 0, 1, 3)  # d0 = 1 + r*(1/2 + ...)
    asm.fmadd_d(0, 0, 1, 3)  # d0 = 1 + r*(1 + ...)

    # Scale by 2^k via IEEE-754 exponent construction: ((k + 1023) << 52)
    asm.add_imm(9, 9, 1023)
    asm.lsl_imm(9, 9, 52)
    asm.fmov_d_x(4, 9)
    asm.fmul_d(0, 0, 4)
    asm.ret()


def emit_phi_f64_fn(asm: Arm64Asm) -> None:
    """Compute phi(d0) = (1 - exp(-d0)) / d0 stably for all d0 including d0 -> 0.

    Preserves x19-x28, d8-d15, FP, LR. Clobbers x9-x12, d0-d6.
    """
    asm.add_f64("c_phi_eps", 1e-7)
    asm.add_f64("c_neg_half", -0.5)
    asm.add_f64("c_sixth", 1.0 / 6.0)
    asm.add_f64("c_neg_24th", -1.0 / 24.0)

    asm.label("_phi_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fabs_d(6, 0)
    asm.ldr_d_lit(5, "c_phi_eps")
    asm.fcmp_d(6, 5)
    asm.b_cond("ge", "_phi_large")

    # Small |x| < 1e-7: 1 + x*(-1/2 + x*(1/6 + x*(-1/24)))
    asm.fmov_d(1, 0)
    asm.ldr_d_lit(0, "c_neg_24th")
    asm.ldr_d_lit(2, "c_sixth")
    asm.fmadd_d(0, 0, 1, 2)
    asm.ldr_d_lit(2, "c_neg_half")
    asm.fmadd_d(0, 0, 1, 2)
    asm.ldr_d_lit(2, "c_one")
    asm.fmadd_d(0, 0, 1, 2)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_phi_large")
    asm.fmov_d(6, 0)  # save x in d6 (not touched by _exp_f64)
    asm.fneg_d(0, 0)  # -x
    asm.bl("_exp_f64")  # d0 = exp(-x)
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(0, 1, 0)  # 1 - exp(-x)
    asm.fdiv_d(0, 0, 6)  # (1 - exp(-x)) / x
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_conv_f64_fn(asm: Arm64Asm) -> None:
    """Compute par-bond convexity C(d0=r0, d1=t) = 2 * t^2 * (1 - (1+x)*exp(-x)) / x^2.

    Preserves x19-x28, d8-d15, FP, LR. Clobbers x9-x12, d0-d7.
    """
    asm.add_f64("c_conv_eps", 1e-5)
    asm.add_f64("c_two", 2.0)
    asm.add_f64("c_neg_2_3", -2.0 / 3.0)
    asm.add_f64("c_quarter", 0.25)
    asm.add_f64("c_neg_1_15", -1.0 / 15.0)

    asm.label("_conv_f64")
    asm.stp_pre(FP, LR, SP, -16)
    asm.fmov_d(7, 1)  # d7 = t
    asm.fmul_d(6, 0, 1)  # d6 = x = r0 * t
    asm.fabs_d(5, 6)
    asm.ldr_d_lit(4, "c_conv_eps")
    asm.fcmp_d(5, 4)
    asm.b_cond("ge", "_conv_large")

    # Small |x| < 1e-5: t^2 * (1 + x*(-2/3 + x*(1/4 + x*(-1/15))))
    asm.ldr_d_lit(0, "c_neg_1_15")
    asm.ldr_d_lit(2, "c_quarter")
    asm.fmadd_d(0, 0, 6, 2)
    asm.ldr_d_lit(2, "c_neg_2_3")
    asm.fmadd_d(0, 0, 6, 2)
    asm.ldr_d_lit(2, "c_one")
    asm.fmadd_d(0, 0, 6, 2)
    asm.fmul_d(1, 7, 7)
    asm.fmul_d(0, 0, 1)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()

    asm.label("_conv_large")
    asm.fneg_d(0, 6)
    asm.bl("_exp_f64")  # d0 = exp(-x), d6=x, d7=t preserved
    asm.ldr_d_lit(1, "c_one")
    asm.fadd_d(2, 1, 6)  # 1 + x
    asm.fmsub_d(0, 2, 0, 1)  # 1 - (1+x)*exp(-x)
    asm.fmul_d(3, 7, 7)  # t^2
    asm.ldr_d_lit(4, "c_two")
    asm.fmul_d(3, 3, 4)  # 2 * t^2
    asm.fmul_d(0, 0, 3)  # 2 * t^2 * num
    asm.fmul_d(5, 6, 6)  # x^2
    asm.fdiv_d(0, 0, 5)
    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_basel6_shocks_fn(asm: Arm64Asm) -> None:
    """Compute the 6 Basel SRP31 raw rate shocks dR[0..5] at maturity d0 = t, storing to [x0 + 0..40].

    Uses r_par=[x19+32], r_short=[x19+40], r_long=[x19+48].
    Preserves x0, x19-x28, d8-d15. Clobbers x9-x12, d0-d7.
    """
    asm.add_f64("c_neg_025", -0.25)
    asm.add_f64("c_neg_065", -0.65)
    asm.add_f64("c_pos_090", 0.90)
    asm.add_f64("c_pos_080", 0.80)
    asm.add_f64("c_neg_060", -0.60)

    asm.label("_basel6_shocks")
    asm.stp_pre(FP, LR, SP, -16)
    asm.stp_pre(0, 1, SP, -16)  # save x0 (dst ptr)
    asm.ldr_d_lit(1, "c_neg_025")
    asm.fmul_d(0, 0, 1)  # -t / 4
    asm.bl("_exp_f64")  # d0 = S_short = exp(-t/4)
    asm.ldp_post(0, 1, SP, 16)  # restore x0

    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(1, 1, 0)  # d1 = S_long = 1 - S_short

    asm.ldr_d(2, 19, 32)  # d2 = r_par
    asm.ldr_d(3, 19, 40)  # d3 = r_short
    asm.ldr_d(4, 19, 48)  # d4 = r_long

    # [0] Parallel Up = +r_par
    asm.str_d(2, 0, 0)
    # [1] Parallel Down = -r_par
    asm.fneg_d(5, 2)
    asm.str_d(5, 0, 8)

    # d6 = r_short * S_short, d7 = r_long * S_long
    asm.fmul_d(6, 3, 0)
    asm.fmul_d(7, 4, 1)

    # [2] Steepener = -0.65 * (r_short * S_short) + 0.90 * (r_long * S_long)
    asm.ldr_d_lit(5, "c_neg_065")
    asm.fmul_d(5, 5, 6)
    asm.ldr_d_lit(2, "c_pos_090")
    asm.fmadd_d(5, 2, 7, 5)
    asm.str_d(5, 0, 16)

    # [3] Flattener = +0.80 * (r_short * S_short) - 0.60 * (r_long * S_long)
    asm.ldr_d_lit(5, "c_pos_080")
    asm.fmul_d(5, 5, 6)
    asm.ldr_d_lit(2, "c_neg_060")
    asm.fmadd_d(5, 2, 7, 5)
    asm.str_d(5, 0, 24)

    # [4] Short Up = +r_short * S_short
    asm.str_d(6, 0, 32)
    # [5] Short Down = -r_short * S_short
    asm.fneg_d(5, 6)
    asm.str_d(5, 0, 40)

    asm.ldp_post(FP, LR, SP, 16)
    asm.ret()


def emit_check_f64_finite_range(asm: Arm64Asm, ptr_reg: int, count_reg: int, lbl_prefix: str) -> None:
    """Check `count_reg` f64 values starting at `ptr_reg` for NaN/Inf (exponent == 0x7FF -> exit 4)."""
    asm.mov(9, ptr_reg)
    asm.mov(10, count_reg)
    loop_lbl = f"{lbl_prefix}_loop"
    done_lbl = f"{lbl_prefix}_done"
    asm.cbz(10, done_lbl)
    asm.label(loop_lbl)
    asm.ldr_x_post(11, 9, 8)
    asm.ubfx(12, 11, 52, 11)
    asm.cmp_imm(12, 0x7FF)
    asm.b_cond("eq", "_err_nonfinite")
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", loop_lbl)
    asm.label(done_lbl)


def build_irrbb_binary(out_path: pathlib.Path) -> dict:
    asm = Arm64Asm()

    # Constants used across kernels
    asm.add_f64("c_0875", 0.875)
    asm.add_f64("c_0375", 0.375)
    asm.add_f64("c_max_f64", 1e308)
    asm.add_u64("c_billion", 1_000_000_000)

    # =========================================================================
    # ENTRY POINT: _start(argc=x0, argv=x1)
    # =========================================================================
    asm.label("_start")
    # Save stack frame for stat buffers (2 * 144 = 288 -> reserve 320 bytes, 16-byte aligned)
    asm.sub_imm(SP, SP, 320)

    # Check argc == 3 (prog, input.bin, output.bin)
    asm.cmp_imm(0, 3)
    asm.b_cond("eq", "_argc_ok")
    emit_exit(asm, 1)

    asm.label("_argc_ok")
    asm.ldr_x(19, 1, 8)  # x19 = in_path (temporarily)
    asm.ldr_x(25, 1, 16)  # x25 = out_path

    # Open input file O_RDONLY
    asm.mov(0, 19)
    asm.movz(1, 0)  # O_RDONLY
    asm.movz(2, 0)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_in_open_ok")
    emit_exit(asm, 2)

    asm.label("_in_open_ok")
    asm.mov(14, 0)  # x14 = in_fd

    # fstat64(in_fd, SP + 0) -> 144-byte struct stat at [SP + 0]
    asm.mov(0, 14)
    asm.mov_sp(1, SP)
    asm.movz(16, SYS_FSTAT64)
    asm.svc(0x80)
    asm.b_cond("cc", "_fstat_ok")
    asm.mov(0, 14)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)

    asm.label("_fstat_ok")
    # Extract in_dev (u32 @ +0), in_ino (u64 @ +8), in_size (u64 @ +96)
    asm.ldr_w(12, SP, 0)  # x12 = in_dev
    asm.ldr_x(13, SP, 8)  # x13 = in_ino
    asm.ldr_x(15, SP, 96)  # x15 = in_size

    # Minimum input size check: in_size >= 1152
    asm.mov_imm64(9, 1152)
    asm.cmp(15, 9)
    asm.b_cond("hs", "_insize_min_ok")
    asm.mov(0, 14)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)

    asm.label("_insize_min_ok")
    # Save in_dev, in_ino, in_size on stack [SP+288..311] before syscalls
    asm.str_x(12, SP, 288)
    asm.str_x(13, SP, 296)
    asm.str_x(15, SP, 304)

    # mmap(NULL, in_size, PROT_READ, MAP_PRIVATE, in_fd, 0)
    asm.movz(0, 0)
    asm.mov(1, 15)
    asm.movz(2, PROT_READ)
    asm.movz(3, MAP_PRIVATE)
    asm.mov(4, 14)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_in_mmap_ok")
    asm.mov(0, 14)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)
    emit_exit(asm, 2)

    asm.label("_in_mmap_ok")
    asm.mov(19, 0)  # x19 = in_ptr (permanent!)
    # close(in_fd)
    asm.mov(0, 14)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # =========================================================================
    # HEADER & SIZE VALIDATION (exit 3 on failure)
    # =========================================================================
    asm.ldr_w(9, 19, 0)
    asm.mov_imm64(10, 0x42525249)  # "IRRB"
    asm.cmp(9, 10)
    asm.b_cond("ne", "_err_header")

    asm.ldr_w(9, 19, 4)  # version == 1
    asm.cmp_imm(9, 1)
    asm.b_cond("ne", "_err_header")

    asm.ldr_w(22, 19, 8)  # x22 = n_banks
    asm.cbz(22, "_err_header")
    asm.mov_imm64(10, 1_000_000)
    asm.cmp(22, 10)
    asm.b_cond("hi", "_err_header")

    asm.ldr_w(23, 19, 12)  # x23 = n_pad == (n_banks + 1) & ~1
    asm.add_imm(9, 22, 1)
    asm.mov_imm64(10, ~1 & 0xFFFFFFFFFFFFFFFF)
    asm.and_reg(9, 9, 10)
    asm.cmp(23, 9)
    asm.b_cond("ne", "_err_header")

    # n_stress == 50, n_tau == 5, n_beta == 5
    asm.ldr_w(9, 19, 16)
    asm.cmp_imm(9, 50)
    asm.b_cond("ne", "_err_header")
    asm.ldr_w(9, 19, 20)
    asm.cmp_imm(9, 5)
    asm.b_cond("ne", "_err_header")
    asm.ldr_w(9, 19, 24)
    asm.cmp_imm(9, 5)
    asm.b_cond("ne", "_err_header")

    # Overflow-safe expected input size check: 1152 + n_pad * 128 == in_size
    asm.lsl_imm(24, 23, 3)  # x24 = arr_bytes = n_pad * 8 (<= 8,000,000)
    asm.lsl_imm(9, 24, 4)  # 16 * arr_bytes = n_pad * 128
    asm.add_imm(9, 9, 1152)
    asm.ldr_x(15, SP, 304)  # in_size
    asm.cmp(15, 9)
    asm.b_cond("ne", "_err_header")

    # Compute x27 = n_even = n_banks & ~1, x28 = in_arrays = in_ptr + 1152
    asm.mov_imm64(10, ~1 & 0xFFFFFFFFFFFFFFFF)
    asm.and_reg(27, 22, 10)
    asm.add_imm(28, 19, 1152)

    # =========================================================================
    # STRICT FINITENESS & DOMAIN VALIDATION (exit 4 on NaN, +/-Inf, bad domain)
    # =========================================================================
    # 1) Header 10 f64s at [in_ptr + 32..111]
    asm.add_imm(0, 19, 32)
    asm.movz(1, 10)
    emit_check_f64_finite_range(asm, 0, 1, "_fin_hdr")

    # 2) Parameter tables: 127 f64s at [in_ptr + 128..1143] (6+6+50+50+5+5+5 = 127)
    asm.add_imm(0, 19, 128)
    asm.movz(1, 127)
    emit_check_f64_finite_range(asm, 0, 1, "_fin_tbl")

    # 3) All 16 * n_pad bank array f64s at [in_arrays]
    asm.lsl_imm(1, 23, 4)  # 16 * n_pad
    emit_check_f64_finite_range(asm, 28, 1, "_fin_arr")

    # 4) Domain checks: base_tau >= 0, 0 <= base_beta <= 1, outlier_thresh > 0
    asm.ldr_d(0, 19, 64)  # base_tau
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_err_nonfinite")

    asm.ldr_d(0, 19, 72)  # base_beta
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_err_nonfinite")
    asm.ldr_d_lit(1, "c_one")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_err_nonfinite")

    asm.ldr_d(0, 19, 80)  # outlier_thresh > 0
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_err_nonfinite")

    # t_contract[0..5] >= 0
    asm.add_imm(9, 19, 128)
    asm.movz(10, 6)
    asm.label("_chk_tc_loop")
    asm.ldr_d(0, 9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_err_nonfinite")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_chk_tc_loop")

    # tau_grid[0..4] >= 0 and 0 <= beta_grid[0..4] <= 1
    asm.add_imm(9, 19, 1024)
    asm.movz(10, 5)
    asm.label("_chk_tau_loop")
    asm.ldr_d(0, 9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_err_nonfinite")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_chk_tau_loop")

    asm.add_imm(9, 19, 1104)
    asm.movz(10, 5)
    asm.ldr_d_lit(1, "c_one")
    asm.label("_chk_beta_loop")
    asm.ldr_d(0, 9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("lt", "_err_nonfinite")
    asm.fcmp_d(0, 1)
    asm.b_cond("gt", "_err_nonfinite")
    asm.add_imm(9, 9, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_chk_beta_loop")

    # T1[0..n_banks-1] > 0 and ASSET[0..n_banks-1] >= 0
    asm.movz(11, 14)
    asm.mul(9, 11, 24)
    asm.add(9, 28, 9)  # T1 ptr
    asm.add(11, 9, 24)  # ASSET ptr
    asm.mov(10, 22)  # n_banks
    asm.label("_chk_t1_loop")
    asm.ldr_d(0, 9, 0)
    asm.fcmp_d_zero(0)
    asm.b_cond("le", "_err_nonfinite")
    asm.ldr_d(1, 11, 0)
    asm.fcmp_d_zero(1)
    asm.b_cond("lt", "_err_nonfinite")
    asm.add_imm(9, 9, 8)
    asm.add_imm(11, 11, 8)
    asm.subs_imm(10, 10, 1)
    asm.b_cond("ne", "_chk_t1_loop")

    # =========================================================================
    # (st_dev, st_ino) INPUT == OUTPUT ALIASING GUARD BEFORE O_TRUNC (exit 5)
    # =========================================================================
    asm.mov(0, 25)  # out_path
    asm.add_imm(1, SP, 144)  # struct stat st_out at SP + 144
    asm.movz(16, SYS_STAT64)
    asm.svc(0x80)
    asm.b_cond("cs", "_alias_ok")  # output does not exist -> cannot alias input!
    # Output exists: compare (st_dev, st_ino)
    asm.ldr_w(9, SP, 144)  # out_dev
    asm.ldr_x(10, SP, 152)  # out_ino
    asm.ldr_x(12, SP, 288)  # in_dev
    asm.ldr_x(13, SP, 296)  # in_ino
    asm.cmp(9, 12)
    asm.b_cond("ne", "_alias_ok")
    asm.cmp(10, 13)
    asm.b_cond("ne", "_alias_ok")
    emit_exit(asm, 5)

    asm.label("_alias_ok")

    # =========================================================================
    # ALLOCATE OUTPUT & SCRATCHPAD BUFFERS VIA ANONYMOUS MMAP (exit 6 on OOM)
    # =========================================================================
    # out_size = 1760 + 21 * arr_bytes
    asm.movz(9, 21)
    asm.mul(26, 9, 24)
    asm.add_imm(26, 26, 1760)

    asm.movz(0, 0)
    asm.mov(1, 26)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_out_mmap_ok")
    emit_exit(asm, 6)
    asm.label("_out_mmap_ok")
    asm.mov(20, 0)  # x20 = out_ptr

    # scratch_size = SCR_ARRAYS_OFF + 13 * arr_bytes
    asm.movz(9, 13)
    asm.mul(1, 9, 24)
    asm.mov_imm64(10, SCR_ARRAYS_OFF)
    asm.add(1, 1, 10)
    asm.movz(0, 0)
    asm.movz(2, PROT_READ | PROT_WRITE)
    asm.movz(3, MAP_PRIVATE | MAP_ANON)
    asm.movn(4, 0)
    asm.movz(5, 0)
    asm.movz(16, SYS_MMAP)
    asm.svc(0x80)
    asm.b_cond("cc", "_scr_mmap_ok")
    emit_exit(asm, 6)
    asm.label("_scr_mmap_ok")
    asm.mov(21, 0)  # x21 = scr_ptr

    # Pre-store +/- outlier_thresh into scratchpad
    asm.ldr_d(0, 19, 80)
    asm.str_d(0, 21, SCR_THRESH_POS)
    asm.fneg_d(0, 0)
    asm.str_d(0, 21, SCR_THRESH_NEG)

    # =========================================================================
    # START HARDWARE TIMER (CNTFRQ_EL0 + CNTVCT_EL0)
    # =========================================================================
    asm.mrs_cntfrq(9)
    asm.str_x(9, 21, SCR_CNTFRQ)
    asm.isb()
    asm.mrs_cntvct(9)
    asm.str_x(9, 21, SCR_T0_TICKS)

    # =========================================================================
    # KERNEL 1: EXACT 2026 BASEL SRP31 6-SHOCK + 50-STRESS CURVE & PRICE DELTAS
    # =========================================================================
    # 1a) Compute dur_c[0..5] and conv_c[0..5] for contractual buckets
    asm.movz(13, 0)  # k = 0..5
    asm.label("_k1_dur_loop")
    asm.add_imm(9, 19, 128)  # t_contract
    asm.ldr_d_reg(8, 9, 13)  # d8 = t_k
    asm.add_imm(9, 19, 176)  # r0_contract
    asm.ldr_d_reg(9, 9, 13)  # d9 = r0_k

    # dur_c[k] = t_k * phi(r0_k * t_k)
    asm.fmul_d(0, 9, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.add_imm(10, 21, SCR_DUR_C)
    asm.str_d_reg(0, 10, 13)

    # conv_c[k] = _conv_f64(r0_k, t_k)
    asm.fmov_d(0, 9)
    asm.fmov_d(1, 8)
    asm.bl("_conv_f64")
    asm.add_imm(10, 21, SCR_CONV_C)
    asm.str_d_reg(0, 10, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 6)
    asm.b_cond("lo", "_k1_dur_loop")

    # 1b) Baseline NMD constants at base_tau: e0_btau, dur_btau, conv_btau
    asm.ldr_d(8, 19, 64)  # d8 = base_tau
    asm.ldr_d(9, 19, 96)  # d9 = r0_base_tau
    asm.fmul_d(0, 9, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.str_d(0, 21, SCR_E0_BTAU)  # e0_btau = exp(-r0_btau * base_tau)

    asm.fmul_d(0, 9, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.str_d(0, 21, SCR_DUR_BTAU)  # dur_btau = base_tau * phi(r0_btau * base_tau)

    asm.fmov_d(0, 9)
    asm.fmov_d(1, 8)
    asm.bl("_conv_f64")
    asm.str_d(0, 21, SCR_CONV_BTAU)

    # 1c) For each contractual bucket k = 0..5, compute dp_contract[0..55][k]
    #     and for k=0,1 store dr_eff_b0[0..5], dr_eff_b1[0..5]!
    asm.movz(13, 0)  # x13 = k (0..5)
    asm.label("_k1_bkt_loop")
    asm.add_imm(9, 19, 128)
    asm.ldr_d_reg(8, 9, 13)  # d8 = t_k
    asm.add_imm(9, 19, 176)
    asm.ldr_d_reg(9, 9, 13)  # d9 = r0_k
    asm.ldr_d(10, 19, 56)  # d10 = rate_floor

    # Compute 6 Basel raw shocks at t_k -> [scr_ptr + SCR_BASEL_SCALARS]
    asm.fmov_d(0, 8)
    asm.add_imm(0, 21, SCR_BASEL_SCALARS)
    asm.bl("_basel6_shocks")

    # Loop s = 0..5 (Basel)
    asm.movz(14, 0)  # x14 = s
    asm.label("_k1_bkt_basel_loop")
    asm.add_imm(9, 21, SCR_BASEL_SCALARS)
    asm.ldr_d_reg(11, 9, 14)  # d11 = dR_raw
    asm.fadd_d(11, 9, 11)  # r_raw = r0_k + dR_raw
    asm.fmax_d(11, 11, 10)  # d11 = r_shock = max(rate_floor, r_raw)
    asm.fsub_d(12, 11, 9)  # d12 = dr_eff = r_shock - r0_k

    # If k == 0, store dr_eff -> SCR_DR_EFF_B0[s]; if k == 1 -> SCR_DR_EFF_B1[s]
    asm.cbnz(13, "_k1_not_k0")
    asm.add_imm(9, 21, SCR_DR_EFF_B0)
    asm.str_d_reg(12, 9, 14)
    asm.b("_k1_after_nii_save")
    asm.label("_k1_not_k0")
    asm.cmp_imm(13, 1)
    asm.b_cond("ne", "_k1_after_nii_save")
    asm.add_imm(9, 21, SCR_DR_EFF_B1)
    asm.str_d_reg(12, 9, 14)
    asm.label("_k1_after_nii_save")

    # dp = -dr_eff * t_k * phi(r_shock * t_k)
    asm.fmul_d(0, 11, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 12)
    asm.fneg_d(0, 0)
    # store at dp_contract[s * 6 + k] = scr_ptr + (s * 6 + k) * 8
    asm.movz(9, 6)
    asm.madd(9, 14, 9, 13)  # s * 6 + k
    asm.str_d_reg(0, 21, 9)

    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 6)
    asm.b_cond("lo", "_k1_bkt_basel_loop")

    # Compute S_short(t_k) = exp(-t_k/4) -> d13, S_long(t_k) = 1 - S_short -> d14
    asm.ldr_d_lit(1, "c_neg_025")
    asm.fmul_d(0, 8, 1)
    asm.bl("_exp_f64")
    asm.fmov_d(13, 0)  # d13 = S_short(t_k)
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(14, 1, 13)  # d14 = S_long(t_k)

    # Loop m = 0..49 (50 custom stress scenarios -> s = 6 + m)
    asm.movz(14, 0)  # x14 = m
    asm.label("_k1_bkt_stress_loop")
    asm.add_imm(9, 19, 224)  # stress_dshort
    asm.ldr_d_reg(11, 9, 14)
    asm.add_imm(9, 19, 624)  # stress_dlong
    asm.ldr_d_reg(12, 9, 14)
    asm.fmul_d(11, 11, 13)
    asm.fmadd_d(11, 12, 14, 11)  # dR_raw = dshort*S_short + dlong*S_long
    asm.fadd_d(11, 9, 11)  # r0_k + dR_raw
    asm.fmax_d(11, 11, 10)  # d11 = r_shock
    asm.fsub_d(12, 11, 9)  # d12 = dr_eff

    asm.fmul_d(0, 11, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 12)
    asm.fneg_d(0, 0)

    asm.add_imm(15, 14, 6)  # s = m + 6
    asm.movz(9, 6)
    asm.madd(9, 15, 9, 13)
    asm.str_d_reg(0, 21, 9)

    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 50)
    asm.b_cond("lo", "_k1_bkt_stress_loop")

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 6)
    asm.b_cond("lo", "_k1_bkt_loop")

    # 1d) Compute dp_nib_base[0..55] and dp_ib_base[0..55] at (base_tau, base_beta)
    asm.ldr_d(8, 19, 64)  # d8 = base_tau
    asm.ldr_d(9, 19, 96)  # d9 = r0_base_tau
    asm.ldr_d(10, 19, 56)  # d10 = rate_floor
    asm.ldr_d(15, 21, SCR_E0_BTAU)  # d15 = e0_btau

    # 6 Basel raw shocks at base_tau
    asm.fmov_d(0, 8)
    asm.add_imm(0, 21, SCR_BASEL_SCALARS)
    asm.bl("_basel6_shocks")

    asm.movz(14, 0)  # s = 0..5
    asm.label("_k1_nmd_basel_loop")
    asm.add_imm(9, 21, SCR_BASEL_SCALARS)
    asm.ldr_d_reg(11, 9, 14)
    asm.fadd_d(11, 9, 11)
    asm.fmax_d(11, 11, 10)  # d11 = r_shock
    asm.fsub_d(12, 11, 9)  # d12 = dr_eff

    # dp_nib_base[s] = -(exp(-r_shock * base_tau) - e0_btau) = e0_btau - exp(-r_shock * base_tau)
    asm.fmul_d(0, 11, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.fsub_d(0, 15, 0)
    asm.add_imm(9, 21, SCR_DP_NIB_BASE)
    asm.str_d_reg(0, 9, 14)

    # dp_ib_base[s] = -(1 - base_beta) * (-dr_eff * base_tau * phi(r_shock * base_tau))
    #               = +(1 - base_beta) * dr_eff * base_tau * phi(r_shock * base_tau)
    asm.fmul_d(0, 11, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 12)
    asm.ldr_d_lit(1, "c_one")
    asm.ldr_d(2, 19, 72)  # base_beta
    asm.fsub_d(1, 1, 2)  # 1 - base_beta
    asm.fmul_d(0, 0, 1)
    asm.add_imm(9, 21, SCR_DP_IB_BASE)
    asm.str_d_reg(0, 9, 14)

    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 6)
    asm.b_cond("lo", "_k1_nmd_basel_loop")

    # 50 Stress scenarios at base_tau
    asm.ldr_d_lit(1, "c_neg_025")
    asm.fmul_d(0, 8, 1)
    asm.bl("_exp_f64")
    asm.fmov_d(13, 0)  # S_short(base_tau)
    asm.ldr_d_lit(1, "c_one")
    asm.fsub_d(14, 1, 13)  # S_long(base_tau)

    asm.movz(14, 0)  # m = 0..49
    asm.label("_k1_nmd_stress_loop")
    asm.add_imm(9, 19, 224)
    asm.ldr_d_reg(11, 9, 14)
    asm.add_imm(9, 19, 624)
    asm.ldr_d_reg(12, 9, 14)
    asm.fmul_d(11, 11, 13)
    asm.fmadd_d(11, 12, 14, 11)
    asm.fadd_d(11, 9, 11)
    asm.fmax_d(11, 11, 10)  # r_shock
    asm.fsub_d(12, 11, 9)  # dr_eff

    asm.fmul_d(0, 11, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.fsub_d(0, 15, 0)
    asm.add_imm(15, 14, 6)  # s = m + 6
    asm.add_imm(9, 21, SCR_DP_NIB_BASE)
    asm.str_d_reg(0, 9, 15)

    asm.fmul_d(0, 11, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 12)
    asm.ldr_d_lit(1, "c_one")
    asm.ldr_d(2, 19, 72)
    asm.fsub_d(1, 1, 2)
    asm.fmul_d(0, 0, 1)
    asm.add_imm(9, 21, SCR_DP_IB_BASE)
    asm.str_d_reg(0, 9, 15)

    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 50)
    asm.b_cond("lo", "_k1_nmd_stress_loop")

    # 1e) Overnight 6 Basel effective shocks -> SCR_DR_EFF_BON[0..5]
    asm.ldr_d_lit(0, "c_zero")
    asm.add_imm(0, 21, SCR_BASEL_SCALARS)
    asm.bl("_basel6_shocks")
    asm.ldr_d(9, 19, 88)  # r0_overnight
    asm.ldr_d(10, 19, 56)  # rate_floor
    asm.movz(14, 0)
    asm.label("_k1_on_loop")
    asm.add_imm(11, 21, SCR_BASEL_SCALARS)
    asm.ldr_d_reg(11, 11, 14)
    asm.fadd_d(11, 9, 11)
    asm.fmax_d(11, 11, 10)
    asm.fsub_d(11, 11, 9)
    asm.add_imm(12, 21, SCR_DR_EFF_BON)
    asm.str_d_reg(11, 12, 14)
    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 6)
    asm.b_cond("lo", "_k1_on_loop")

    # =========================================================================
    # KERNEL 2A (NEON .2d): PRECOMPUTE CONTRACTUAL GAP G[0..5] = A[0..5] - L[0..5]
    # =========================================================================
    asm.movz(13, 0)  # k = 0..5
    asm.label("_k2a_bkt_loop")
    asm.mul(9, 13, 24)  # k * arr_bytes
    asm.add(10, 28, 9)  # A[k] ptr
    asm.add_imm(11, 13, 6)
    asm.mul(11, 11, 24)
    asm.add(11, 28, 11)  # L[k] ptr
    asm.mov_imm64(12, SCR_ARRAYS_OFF)
    asm.add(12, 21, 12)
    asm.add(12, 12, 9)  # G[k] ptr

    asm.movz(14, 0)  # byte offset 0 .. arr_bytes - 16
    asm.label("_k2a_vec_loop")
    asm.ldr_q_reg(0, 10, 14)
    asm.ldr_q_reg(1, 11, 14)
    asm.fsub_2d(0, 0, 1)
    asm.str_q_reg(0, 12, 14)
    asm.add_imm(14, 14, 16)
    asm.cmp(14, 24)
    asm.b_cond("lo", "_k2a_vec_loop")

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 6)
    asm.b_cond("lo", "_k2a_bkt_loop")

    # =========================================================================
    # KERNEL 2B (NEON .2d): BASELINE EVE, DURATION, DURATION GAP, CONVEXITY
    # =========================================================================
    # Load & broadcast bucket duration/convexity constants into v16..v29
    # v16..v21 = dur_c[0..5], v22..v27 = conv_c[0..5]
    for k in range(6):
        asm.ldr_d(16 + k, 21, SCR_DUR_C + k * 8)
        asm.dup_2d_lane0(16 + k, 16 + k)
        asm.ldr_d(22 + k, 21, SCR_CONV_C + k * 8)
        asm.dup_2d_lane0(22 + k, 22 + k)

    # Precompute scalar NMD multipliers in scratch or v28..v31:
    # v28 = e0_btau
    asm.ldr_d(28, 21, SCR_E0_BTAU)
    asm.dup_2d_lane0(28, 28)
    # v29 = e0_btau * base_tau
    asm.ldr_d(0, 19, 64)  # base_tau
    asm.fmul_d(29, 28, 0)
    asm.dup_2d_lane0(29, 29)
    # v30 = (1 - base_beta) * dur_btau
    asm.ldr_d_lit(1, "c_one")
    asm.ldr_d(2, 19, 72)  # base_beta
    asm.fsub_d(1, 1, 2)  # 1 - base_beta
    asm.ldr_d(3, 21, SCR_DUR_BTAU)
    asm.fmul_d(30, 1, 3)
    asm.dup_2d_lane0(30, 30)
    # v31 = (1 - base_beta) * conv_btau
    asm.ldr_d(3, 21, SCR_CONV_BTAU)
    asm.fmul_d(31, 1, 3)
    asm.dup_2d_lane0(31, 31)
    # Hoist loop-invariant constants into v10 (e0_btau * base_tau^2) and v9 ([1.0, 1.0])
    asm.fmul_d(10, 29, 0)  # e0_btau * base_tau^2
    asm.dup_2d_lane0(10, 10)
    asm.ldr_d_lit(9, "c_one")
    asm.dup_2d_lane0(9, 9)

    # Hoist base pointers: x15=out_banks[0], x11=L[0], x12=out_banks[1], x13=out_banks[4]
    asm.add_imm(15, 20, 1760)
    asm.movz(11, 6)
    asm.mul(11, 11, 24)
    asm.add(11, 28, 11)  # L[0] ptr
    asm.add(12, 15, 24)  # out_banks[1] = bank_dur_a
    asm.lsl_imm(13, 24, 2)  # 4 * arr_bytes
    asm.add(13, 15, 13)  # out_banks[4] = bank_conv_a

    asm.movz(14, 0)  # byte_off = 0 .. arr_bytes - 16
    asm.label("_k2b_vec_loop")
    # Accumulate 6 contractual asset & liability buckets in NEON .2d (k=0 initializes directly, zero eor/movi needed)
    asm.mov(9, 28)  # A[0] ptr
    asm.mov(10, 11)  # L[0] ptr
    asm.ldr_q_reg(0, 9, 14)  # pv_a = A[0]
    asm.ldr_q_reg(3, 10, 14)  # pv_l = L[0]
    asm.fmul_2d(1, 0, 16)  # num_da = A[0] * dur_c[0]
    asm.fmul_2d(2, 0, 22)  # num_ca = A[0] * conv_c[0]
    asm.fmul_2d(4, 3, 16)  # num_dl = L[0] * dur_c[0]
    asm.fmul_2d(5, 3, 22)  # num_cl = L[0] * conv_c[0]
    for k in range(1, 6):
        asm.add(9, 9, 24)
        asm.add(10, 10, 24)
        asm.ldr_q_reg(6, 9, 14)  # A[k]
        asm.ldr_q_reg(7, 10, 14)  # L[k]
        asm.fadd_2d(0, 0, 6)
        asm.fmla_2d(1, 6, 16 + k)
        asm.fmla_2d(2, 6, 22 + k)
        asm.fadd_2d(3, 3, 7)
        asm.fmla_2d(4, 7, 16 + k)
        asm.fmla_2d(5, 7, 22 + k)

    # Add NMD terms: D_nib @ in_arrays + 12*arr_bytes, D_ib @ +13*arr_bytes
    asm.add(10, 10, 24)  # D_nib ptr (since L[5] was 11*arr_bytes)
    asm.ldr_q_reg(6, 10, 14)  # v6 = D_nib
    asm.add(10, 10, 24)  # D_ib ptr
    asm.ldr_q_reg(7, 10, 14)  # v7 = D_ib

    # pv_l += D_nib * e0_btau + D_ib
    asm.fmla_2d(3, 6, 28)
    asm.fadd_2d(3, 3, 7)
    # num_dl += D_nib * (e0_btau * base_tau) + D_ib * ((1-beta)*dur_btau)
    asm.fmla_2d(4, 6, 29)
    asm.fmla_2d(4, 7, 30)
    # num_cl += D_nib * (e0_btau * base_tau^2) + D_ib * ((1-beta)*conv_btau)
    asm.fmla_2d(5, 6, 10)
    asm.fmla_2d(5, 7, 31)

    # bank_base_eve = pv_a - pv_l -> out_banks[0]
    asm.fsub_2d(8, 0, 3)
    asm.str_q_reg(8, 15, 14)

    # Safe denominators for pv_a > 0 and pv_l > 0 using NEON fcmgt + bsl (v9 = [1.0, 1.0])
    # mask_a = (pv_a > 0) -> v11
    asm.fcmgt_2d_zero(11, 0)
    asm.mov_16b(12, 11)
    asm.bsl_16b(12, 0, 9)  # safe_pva = mask_a ? pv_a : 1.0

    # bank_dur_a = mask_a ? (num_da / safe_pva) : 0.0 -> v13, store out_banks[1]
    asm.fdiv_2d(13, 1, 12)
    asm.and_16b(13, 13, 11)
    asm.str_q_reg(13, 12, 14)

    # bank_conv_a = mask_a ? (num_ca / safe_pva) : 0.0 -> store out_banks[4]
    asm.fdiv_2d(6, 2, 12)
    asm.and_16b(6, 6, 11)
    asm.str_q_reg(6, 13, 14)

    # mask_l = (pv_l > 0) -> v14
    asm.fcmgt_2d_zero(14, 3)
    asm.mov_16b(15, 14)
    asm.bsl_16b(15, 3, 9)  # safe_pvl = mask_l ? pv_l : 1.0

    # bank_dur_l = mask_l ? (num_dl / safe_pvl) : 0.0 -> v7, store out_banks[2]
    asm.fdiv_2d(7, 4, 15)
    asm.and_16b(7, 7, 14)
    asm.add(9, 12, 24)  # out_banks[2]
    asm.str_q_reg(7, 9, 14)

    # bank_dur_gap = mask_a ? (dur_a - (pv_l / safe_pva) * dur_l) : 0.0 -> store out_banks[3]
    asm.fdiv_2d(8, 3, 12)  # pv_l / safe_pva
    asm.mov_16b(6, 13)  # dur_a
    asm.fmls_2d(6, 8, 7)  # dur_a - (pv_l / safe_pva) * dur_l
    asm.and_16b(6, 6, 11)
    asm.add(9, 9, 24)  # out_banks[3]
    asm.str_q_reg(6, 9, 14)

    # bank_conv_l = mask_l ? (num_cl / safe_pvl) : 0.0 -> store out_banks[5]
    asm.fdiv_2d(6, 5, 15)
    asm.and_16b(6, 6, 14)
    asm.add(10, 13, 24)  # out_banks[5]
    asm.str_q_reg(6, 10, 14)

    asm.add_imm(14, 14, 16)
    asm.cmp(14, 24)
    asm.b_cond("lo", "_k2b_vec_loop")

    # =========================================================================
    # KERNEL 2C (NEON .2d): ALL 56 SCENARIOS (6 BASEL + 50 STRESS) x ALL BANKS
    # =========================================================================
    # Initialize bank_worst_deve (out_banks[6]) to +1e308 and bank_max_abs (scr + 12*arr_bytes) to 0.0
    asm.ldr_d_lit(0, "c_max_f64")
    asm.dup_2d_lane0(0, 0)
    asm.zero_q(1)
    asm.movz(9, 6)
    asm.mul(9, 9, 24)
    asm.add(10, 15, 9)  # out_banks[6] = bank_worst_deve
    asm.movz(9, 12)
    asm.mul(9, 9, 24)
    asm.mov_imm64(11, SCR_ARRAYS_OFF)
    asm.add(11, 21, 11)
    asm.add(11, 11, 9)  # bank_max_abs
    asm.movz(14, 0)
    asm.label("_k2c_init_loop")
    asm.str_q_reg(0, 10, 14)
    asm.str_q_reg(1, 11, 14)
    asm.add_imm(14, 14, 16)
    asm.cmp(14, 24)
    asm.b_cond("lo", "_k2c_init_loop")

    # Broadcast -thresh -> v24
    asm.ldr_d(24, 21, SCR_THRESH_NEG)
    asm.dup_2d_lane0(24, 24)

    # Precompute base pointers on stack or registers? We have x0..x17 free!
    # Keep x13 = scenario s (0..55). Inside scenario loop:
    #   x0..x5 = G[0..5] ptrs
    #   x6 = D_nib ptr, x7 = D_ib ptr, x8 = T1 ptr
    #   x9 = deve_c_basel[s] ptr (for s<6), x10 = bank_deve_basel[s] ptr (for s<6)
    #   x11 = bank_worst_deve ptr, x12 = bank_max_abs ptr
    #   x14 = byte_off, x15 = n_even * 8, x16 = outlier_cnt
    asm.movz(13, 0)  # s = 0..55
    asm.label("_k2c_scen_loop")

    # Load and broadcast dp_contract[s][0..5] -> v16..v21, dp_nib_base[s] -> v22, dp_ib_base[s] -> v23
    asm.movz(9, 6)
    asm.mul(9, 13, 9)
    asm.lsl_imm(9, 9, 3)  # s * 48
    asm.add(9, 21, 9)
    for k in range(6):
        asm.ldr_d(16 + k, 9, k * 8)
        asm.dup_2d_lane0(16 + k, 16 + k)
    asm.add_imm(9, 21, SCR_DP_NIB_BASE)
    asm.ldr_d_reg(22, 9, 13)
    asm.dup_2d_lane0(22, 22)
    asm.add_imm(9, 21, SCR_DP_IB_BASE)
    asm.ldr_d_reg(23, 9, 13)
    asm.dup_2d_lane0(23, 23)

    # Set up G[0..5] pointers in x0..x5
    asm.mov_imm64(0, SCR_ARRAYS_OFF)
    asm.add(0, 21, 0)
    for k in range(1, 6):
        asm.add(k, k - 1, 24)
    # D_nib in x6, D_ib in x7, T1 in x8
    asm.movz(9, 12)
    asm.mul(9, 9, 24)
    asm.add(6, 28, 9)  # D_nib
    asm.add(7, 6, 24)  # D_ib
    asm.add(8, 7, 24)  # T1

    # Zero scenario sum vector v25, vector outlier counter v27, scalar outlier counter x16 = 0
    asm.zero_q(25)
    asm.zero_q(27)
    asm.movz(16, 0)
    asm.lsl_imm(15, 27, 3)  # x15 = n_even * 8 (valid paired byte limit)

    # Branch: s < 6 (Basel, stores deve_c_basel & bank_deve_basel & updates worst/max_abs) vs s >= 6 (stress)
    asm.cmp_imm(13, 6)
    asm.b_cond("hs", "_k2c_stress_path")

    # --- BASEL SCENARIO PATH (s = 0..5) ---
    # x9 = deve_c_basel[s] = scr_ptr + SCR_ARRAYS_OFF + (6 + s) * arr_bytes
    asm.add_imm(9, 13, 6)
    asm.mul(9, 9, 24)
    asm.add(9, 0, 9)
    # x10 = bank_deve_basel[s] = out_ptr + 1760 + (9 + s) * arr_bytes
    asm.add_imm(10, 13, 9)
    asm.mul(10, 10, 24)
    asm.add_imm(17, 20, 1760)
    asm.add(10, 17, 10)
    # x11 = bank_worst_deve = out_ptr + 1760 + 6 * arr_bytes
    asm.movz(11, 6)
    asm.mul(11, 11, 24)
    asm.add(11, 17, 11)
    # x12 = bank_max_abs = scr_ptr + SCR_ARRAYS_OFF + 12 * arr_bytes
    asm.movz(12, 12)
    asm.mul(12, 12, 24)
    asm.add(12, 0, 12)

    asm.movz(14, 0)
    asm.cbz(15, "_k2c_basel_tail_check")
    asm.label("_k2c_basel_vec_loop")
    asm.ldr_q_reg(0, 0, 14)
    asm.fmul_2d(0, 0, 16)
    for k in range(1, 6):
        asm.ldr_q_reg(1, k, 14)
        asm.fmla_2d(0, 1, 16 + k)
    # Store contractual Basel dEVE for Pass E behavioral sweep!
    asm.str_q_reg(0, 9, 14)
    # Add NMD terms
    asm.ldr_q_reg(1, 6, 14)
    asm.fmla_2d(0, 1, 22)
    asm.ldr_q_reg(1, 7, 14)
    asm.fmla_2d(0, 1, 23)
    # Store full bank_deve_basel[s]
    asm.str_q_reg(0, 10, 14)
    # Update bank_worst_deve = min(worst, v0)
    asm.ldr_q_reg(2, 11, 14)
    asm.fmin_2d(2, 2, 0)
    asm.str_q_reg(2, 11, 14)
    # Update bank_max_abs = max(max_abs, |v0|)
    asm.fabs_2d(3, 0)
    asm.ldr_q_reg(2, 12, 14)
    asm.fmax_2d(2, 2, 3)
    asm.str_q_reg(2, 12, 14)
    # Accumulate scenario dEVE sum (both lanes valid since byte_off < n_even*8)
    asm.fadd_2d(25, 25, 0)
    # Outlier test: v0 < -thresh * T1  <=>  (-thresh * T1) > v0 (accumulated in NEON v27, zero umov in loop!)
    asm.ldr_q_reg(4, 8, 14)
    asm.fmul_2d(4, 4, 24)  # -thresh * T1
    asm.fcmgt_2d(4, 4, 0)  # all-1s (-1) in lane if (-thresh * T1) > dEVE
    asm.sub_2d(27, 27, 4)

    asm.add_imm(14, 14, 16)
    asm.cmp(14, 15)
    asm.b_cond("lo", "_k2c_basel_vec_loop")

    asm.label("_k2c_basel_tail_check")
    asm.umov_x_d(16, 27, 0)
    asm.umov_x_d(17, 27, 1)
    asm.add(16, 16, 17)
    # Handle odd final bank (index n_even, byte offset x15) if n_banks is odd!
    asm.tbz(22, 0, "_k2c_scen_store")
    # Vector compute on last pair (slot n_even valid, slot n_even+1 is padding)
    asm.ldr_q_reg(0, 0, 15)
    asm.fmul_2d(0, 0, 16)
    for k in range(1, 6):
        asm.ldr_q_reg(1, k, 15)
        asm.fmla_2d(0, 1, 16 + k)
    asm.str_q_reg(0, 9, 15)
    asm.ldr_q_reg(1, 6, 15)
    asm.fmla_2d(0, 1, 22)
    asm.ldr_q_reg(1, 7, 15)
    asm.fmla_2d(0, 1, 23)
    asm.str_q_reg(0, 10, 15)
    asm.ldr_q_reg(2, 11, 15)
    asm.fmin_2d(2, 2, 0)
    asm.str_q_reg(2, 11, 15)
    asm.fabs_2d(3, 0)
    asm.ldr_q_reg(2, 12, 15)
    asm.fmax_2d(2, 2, 3)
    asm.str_q_reg(2, 12, 15)
    # Add ONLY lane 0 to sum and outlier count!
    asm.faddp_d_2d(26, 25)  # reduce v25 -> d26
    asm.fadd_d(26, 26, 0)  # + lane 0 (d0)
    asm.add(17, 8, 15)
    asm.ldr_d(4, 17, 0)
    asm.fmul_d(4, 4, 24)
    asm.fcmp_d(0, 4)
    asm.cinc(16, 16, "lt")
    asm.b("_k2c_scen_store_scalar")

    # --- STRESS SCENARIO PATH (s = 6..55, 2x UNROLLED 4 BANKS/ITER WITH LDP Q + NEON SUB.2D!) ---
    asm.label("_k2c_stress_path")
    asm.zero_q(26)  # second sum accumulator for 2x unroll
    asm.zero_q(28)  # second outlier count vector accumulator
    # Limit for 4-bank (32-byte) iterations: x9 = (n_even * 8) & ~31
    asm.mov_imm64(10, ~31 & 0xFFFFFFFFFFFFFFFF)
    asm.and_reg(9, 15, 10)
    asm.cbz(9, "_k2c_stress_pair_check")

    asm.label("_k2c_stress_4x_loop")
    # Pair A (banks i, i+1) & Pair B (banks i+2, i+3) via post-index 256-bit LDP Q
    asm.ldp_q_post(0, 1, 0, 32)
    asm.fmul_2d(0, 0, 16)
    asm.fmul_2d(1, 1, 16)
    for k in range(1, 6):
        asm.ldp_q_post(2, 3, k, 32)
        asm.fmla_2d(0, 2, 16 + k)
        asm.fmla_2d(1, 3, 16 + k)
    asm.ldp_q_post(2, 3, 6, 32)
    asm.fmla_2d(0, 2, 22)
    asm.fmla_2d(1, 3, 22)
    asm.ldp_q_post(2, 3, 7, 32)
    asm.fmla_2d(0, 2, 23)
    asm.fmla_2d(1, 3, 23)

    asm.fadd_2d(25, 25, 0)
    asm.fadd_2d(26, 26, 1)

    asm.ldp_q_post(4, 5, 8, 32)
    asm.fmul_2d(4, 4, 24)
    asm.fmul_2d(5, 5, 24)
    asm.fcmgt_2d(4, 4, 0)
    asm.fcmgt_2d(5, 5, 1)
    asm.sub_2d(27, 27, 4)
    asm.sub_2d(28, 28, 5)

    asm.subs_imm(9, 9, 32)
    asm.b_cond("ne", "_k2c_stress_4x_loop")

    asm.fadd_2d(25, 25, 26)
    asm.add_2d(27, 27, 28)

    asm.label("_k2c_stress_pair_check")
    # Bit 1 of n_banks == 1 iff n_even % 4 == 2 (one remaining 2-bank pair at current x0..x8)
    asm.tbz(22, 1, "_k2c_stress_tail_check")
    asm.ldr_q_post(0, 0, 16)
    asm.fmul_2d(0, 0, 16)
    for k in range(1, 6):
        asm.ldr_q_post(1, k, 16)
        asm.fmla_2d(0, 1, 16 + k)
    asm.ldr_q_post(1, 6, 16)
    asm.fmla_2d(0, 1, 22)
    asm.ldr_q_post(1, 7, 16)
    asm.fmla_2d(0, 1, 23)
    asm.fadd_2d(25, 25, 0)
    asm.ldr_q_post(4, 8, 16)
    asm.fmul_2d(4, 4, 24)
    asm.fcmgt_2d(4, 4, 0)
    asm.sub_2d(27, 27, 4)

    asm.label("_k2c_stress_tail_check")
    asm.umov_x_d(16, 27, 0)
    asm.umov_x_d(17, 27, 1)
    asm.add(16, 16, 17)
    asm.tbz(22, 0, "_k2c_scen_store")
    asm.ldr_q(0, 0, 0)
    asm.fmul_2d(0, 0, 16)
    for k in range(1, 6):
        asm.ldr_q(1, k, 0)
        asm.fmla_2d(0, 1, 16 + k)
    asm.ldr_q(1, 6, 0)
    asm.fmla_2d(0, 1, 22)
    asm.ldr_q(1, 7, 0)
    asm.fmla_2d(0, 1, 23)
    asm.faddp_d_2d(26, 25)
    asm.fadd_d(26, 26, 0)
    asm.ldr_d(4, 8, 0)
    asm.fmul_d(4, 4, 24)
    asm.fcmp_d(0, 4)
    asm.cinc(16, 16, "lt")
    asm.b("_k2c_scen_store_scalar")

    asm.label("_k2c_scen_store")
    asm.faddp_d_2d(26, 25)

    asm.label("_k2c_scen_store_scalar")
    # sys_scen_deve[s] @ out_ptr + 128 + s*8
    asm.add_imm(9, 20, 128)
    asm.str_d_reg(26, 9, 13)
    # sys_scen_outliers[s] @ out_ptr + 576 + s*4
    asm.add_imm(9, 20, 576)
    asm.str_w_reg(16, 9, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 56)
    asm.b_cond("lo", "_k2c_scen_loop")

    # =========================================================================
    # KERNEL 2D (NEON .2d): 6 BASEL 12-MONTH NII + PER-BANK RATIOS + SYS SUMS
    # =========================================================================
    # Compute 6 Basel dNII[s][i] = (0.875*dr0)*G0 + (0.375*dr1)*G1 + (-base_beta*dron)*D_ib
    asm.mov_imm64(0, SCR_ARRAYS_OFF)
    asm.add(0, 21, 0)  # G[0]
    asm.add(1, 0, 24)  # G[1]
    asm.movz(9, 13)
    asm.mul(9, 9, 24)
    asm.add(2, 28, 9)  # D_ib
    asm.lsl_imm(15, 27, 3)  # n_even * 8

    asm.movz(13, 0)  # s = 0..5
    asm.label("_k2d_nii_scen_loop")
    asm.add_imm(9, 21, SCR_DR_EFF_B0)
    asm.ldr_d_reg(16, 9, 13)
    asm.ldr_d_lit(3, "c_0875")
    asm.fmul_d(16, 16, 3)
    asm.dup_2d_lane0(16, 16)

    asm.add_imm(9, 21, SCR_DR_EFF_B1)
    asm.ldr_d_reg(17, 9, 13)
    asm.ldr_d_lit(3, "c_0375")
    asm.fmul_d(17, 17, 3)
    asm.dup_2d_lane0(17, 17)

    asm.add_imm(9, 21, SCR_DR_EFF_BON)
    asm.ldr_d_reg(18, 9, 13)
    asm.ldr_d(3, 19, 72)  # base_beta
    asm.fmul_d(18, 18, 3)
    asm.fneg_d(18, 18)
    asm.dup_2d_lane0(18, 18)

    # dst = out_ptr + 1760 + (15 + s) * arr_bytes
    asm.add_imm(10, 13, 15)
    asm.mul(10, 10, 24)
    asm.add_imm(11, 20, 1760)
    asm.add(10, 11, 10)

    asm.zero_q(25)
    asm.movz(14, 0)
    asm.cbz(15, "_k2d_nii_tail")
    asm.label("_k2d_nii_vec_loop")
    asm.ldr_q_reg(4, 0, 14)
    asm.fmul_2d(4, 4, 16)
    asm.ldr_q_reg(5, 1, 14)
    asm.fmla_2d(4, 5, 17)
    asm.ldr_q_reg(5, 2, 14)
    asm.fmla_2d(4, 5, 18)
    asm.str_q_reg(4, 10, 14)
    asm.fadd_2d(25, 25, 4)
    asm.add_imm(14, 14, 16)
    asm.cmp(14, 15)
    asm.b_cond("lo", "_k2d_nii_vec_loop")

    asm.label("_k2d_nii_tail")
    asm.tbz(22, 0, "_k2d_nii_store")
    asm.ldr_q_reg(4, 0, 15)
    asm.fmul_2d(4, 4, 16)
    asm.ldr_q_reg(5, 1, 15)
    asm.fmla_2d(4, 5, 17)
    asm.ldr_q_reg(5, 2, 15)
    asm.fmla_2d(4, 5, 18)
    asm.str_q_reg(4, 10, 15)
    asm.faddp_d_2d(26, 25)
    asm.fadd_d(26, 26, 4)
    asm.b("_k2d_nii_store_scalar")

    asm.label("_k2d_nii_store")
    asm.faddp_d_2d(26, 25)
    asm.label("_k2d_nii_store_scalar")
    asm.add_imm(9, 20, 800)  # sys_basel_dnii[6]
    asm.str_d_reg(26, 9, 13)

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 6)
    asm.b_cond("lo", "_k2d_nii_scen_loop")

    # Compute per-bank worst_pct_t1, max_abs_pct_t1 + system totals + g0_sum/g1_sum/dib_sum!
    asm.add_imm(11, 20, 1760)  # bank_base_eve (out_banks[0])
    asm.movz(9, 6)
    asm.mul(9, 9, 24)
    asm.add(3, 11, 9)  # out_banks[6] = bank_worst_deve
    asm.add(4, 3, 24)  # out_banks[7] = bank_worst_pct_t1
    asm.add(5, 4, 24)  # out_banks[8] = bank_max_abs_pct_t1
    asm.movz(9, 12)
    asm.mul(9, 9, 24)
    asm.add(6, 0, 9)  # scr bank_max_abs
    asm.movz(9, 14)
    asm.mul(9, 9, 24)
    asm.add(7, 28, 9)  # T1
    asm.add(8, 7, 24)  # ASSET
    # Note: x0 = G[0], x1 = G[1], x2 = D_ib still valid!

    # Zero accumulators:
    # v20=sys_assets, v21=sys_t1, v22=sys_base_eve, v23=sys_worst_deve, v24=sys_out_assets
    # v25=g0_sum, v26=g1_sum, v27=dib_sum, v30=adv_cnt_vec, v31=abs_cnt_vec
    # v28=-thresh, v29=+thresh
    for vr in range(20, 28):
        asm.zero_q(vr)
    asm.zero_q(30)
    asm.zero_q(31)
    asm.ldr_d(28, 21, SCR_THRESH_NEG)
    asm.dup_2d_lane0(28, 28)
    asm.ldr_d(29, 21, SCR_THRESH_POS)
    asm.dup_2d_lane0(29, 29)

    asm.movz(14, 0)
    asm.cbz(15, "_k2d_agg_tail")
    asm.label("_k2d_agg_vec_loop")
    asm.ldr_q_reg(9, 7, 14)  # T1
    asm.ldr_q_reg(10, 8, 14)  # ASSET
    asm.ldr_q_reg(11, 11, 14)  # base_eve
    asm.ldr_q_reg(12, 3, 14)  # worst_deve
    asm.ldr_q_reg(13, 6, 14)  # max_abs

    # Ratios
    asm.fdiv_2d(14, 12, 9)  # worst_pct_t1
    asm.str_q_reg(14, 4, 14)
    asm.fdiv_2d(15, 13, 9)  # max_abs_pct_t1
    asm.str_q_reg(15, 5, 14)

    # Sums
    asm.fadd_2d(20, 20, 10)  # assets
    asm.fadd_2d(21, 21, 9)  # T1
    asm.fadd_2d(22, 22, 11)  # base_eve
    asm.fadd_2d(23, 23, 12)  # worst_deve

    asm.ldr_q_reg(14, 0, 14)
    asm.fadd_2d(25, 25, 14)  # g0_sum
    asm.ldr_q_reg(14, 1, 14)
    asm.fadd_2d(26, 26, 14)  # g1_sum
    asm.ldr_q_reg(14, 2, 14)
    asm.fadd_2d(27, 27, 14)  # dib_sum

    # Adverse outlier mask: (-thresh * T1) > worst_deve (NEON sub.2d, zero umov in loop)
    asm.fmul_2d(14, 9, 28)
    asm.fcmgt_2d(14, 14, 12)
    asm.and_16b(15, 10, 14)  # masked ASSET
    asm.fadd_2d(24, 24, 15)  # sys_outlier_assets
    asm.sub_2d(30, 30, 14)

    # Abs outlier mask: max_abs > (+thresh * T1) (NEON sub.2d, zero umov in loop)
    asm.fmul_2d(14, 9, 29)
    asm.fcmgt_2d(14, 13, 14)
    asm.sub_2d(31, 31, 14)

    asm.add_imm(14, 14, 16)
    asm.cmp(14, 15)
    asm.b_cond("lo", "_k2d_agg_vec_loop")

    asm.label("_k2d_agg_tail")
    # Horizontal reduce v20..v27 -> d20..d27 and extract vector outlier counts
    for vr in range(20, 28):
        asm.faddp_d_2d(vr, vr)
    asm.umov_x_d(16, 30, 0)
    asm.umov_x_d(12, 30, 1)
    asm.add(16, 16, 12)
    asm.umov_x_d(17, 31, 0)
    asm.umov_x_d(12, 31, 1)
    asm.add(17, 17, 12)

    asm.tbz(22, 0, "_k2d_agg_store")
    # Last odd bank at byte offset x15
    asm.ldr_q_reg(9, 7, 15)
    asm.ldr_q_reg(12, 3, 15)
    asm.ldr_q_reg(13, 6, 15)
    asm.fdiv_2d(14, 12, 9)
    asm.str_q_reg(14, 4, 15)
    asm.fdiv_2d(15, 13, 9)
    asm.str_q_reg(15, 5, 15)

    # Lane 0 scalar additions
    asm.ldr_q_reg(10, 8, 15)  # d10 = ASSET[n-1]
    asm.ldr_q_reg(11, 11, 15)  # d11 = base_eve[n-1]
    asm.fadd_d(20, 20, 10)
    asm.fadd_d(21, 21, 9)
    asm.fadd_d(22, 22, 11)
    asm.fadd_d(23, 23, 12)
    asm.ldr_q_reg(14, 0, 15)
    asm.fadd_d(25, 25, 14)
    asm.ldr_q_reg(14, 1, 15)
    asm.fadd_d(26, 26, 14)
    asm.ldr_q_reg(14, 2, 15)
    asm.fadd_d(27, 27, 14)

    asm.fmul_d(14, 9, 28)  # -thresh * T1
    asm.fcmp_d(12, 14)
    asm.b_cond("ge", "_k2d_tail_not_adv")
    asm.add_imm(16, 16, 1)
    asm.fadd_d(24, 24, 10)
    asm.label("_k2d_tail_not_adv")
    asm.fmul_d(14, 9, 29)  # +thresh * T1
    asm.fcmp_d(13, 14)
    asm.cinc(17, 17, "gt")

    asm.label("_k2d_agg_store")
    asm.str_w(16, 20, 28)  # outlier_adverse_count
    asm.str_w(17, 20, 32)  # outlier_abs_count
    asm.str_d(20, 20, 56)  # sys_total_assets
    asm.str_d(21, 20, 64)  # sys_total_t1
    asm.str_d(22, 20, 72)  # sys_base_eve
    asm.str_d(23, 20, 80)  # sys_worst_deve_sum
    asm.str_d(24, 20, 88)  # sys_outlier_assets
    # sys_par_up_dnii = sys_basel_dnii[0], sys_par_dn_dnii = sys_basel_dnii[1]
    asm.ldr_d(0, 20, 800)
    asm.str_d(0, 20, 96)
    asm.ldr_d(0, 20, 808)
    asm.str_d(0, 20, 104)
    # Save g0_sum, g1_sum, dib_sum for Kernel 3 NII sweep
    asm.str_d(25, 21, SCR_G0_SUM)
    asm.str_d(26, 21, SCR_G1_SUM)
    asm.str_d(27, 21, SCR_DIB_SUM)

    # =========================================================================
    # KERNEL 3 (NEON .2d): 5x5 BEHAVIORAL (tau_NMD, beta) SWEEP x 6 BASEL x ALL BANKS
    # =========================================================================
    # Outer loop: x13 = ti (0..4)
    asm.movz(13, 0)
    asm.label("_k3_tau_loop")
    asm.add_imm(9, 19, 1024)  # tau_grid
    asm.ldr_d_reg(8, 9, 13)  # d8 = tau
    asm.add_imm(9, 19, 1064)  # r0_tau_grid
    asm.ldr_d_reg(9, 9, 13)  # d9 = r0_t
    asm.ldr_d(10, 19, 56)  # d10 = rate_floor

    # e0_t = exp(-r0_t * tau) -> d15
    asm.fmul_d(0, 9, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.fmov_d(15, 0)

    # 6 Basel raw shocks at tau -> SCR_BASEL_SCALARS
    asm.fmov_d(0, 8)
    asm.add_imm(0, 21, SCR_BASEL_SCALARS)
    asm.bl("_basel6_shocks")

    # Compute sweep_dp_nib[0..5] and sweep_dp_par[0..5]
    asm.movz(14, 0)  # s = 0..5
    asm.label("_k3_tau_dp_loop")
    asm.add_imm(11, 21, SCR_BASEL_SCALARS)
    asm.ldr_d_reg(11, 11, 14)
    asm.fadd_d(11, 9, 11)
    asm.fmax_d(11, 11, 10)  # r_shock
    asm.fsub_d(12, 11, 9)  # dr_eff

    # dp_nib = e0_t - exp(-r_shock * tau)
    asm.fmul_d(0, 11, 8)
    asm.fneg_d(0, 0)
    asm.bl("_exp_f64")
    asm.fsub_d(0, 15, 0)
    asm.add_imm(11, 21, SCR_SWEEP_DP_NIB)
    asm.str_d_reg(0, 11, 14)

    # dp_par_pos = +dr_eff * tau * phi(r_shock * tau) (so dp_ib = (1 - beta) * dp_par_pos)
    asm.fmul_d(0, 11, 8)
    asm.bl("_phi_f64")
    asm.fmul_d(0, 0, 8)
    asm.fmul_d(0, 0, 12)
    asm.add_imm(11, 21, SCR_SWEEP_DP_PAR)
    asm.str_d_reg(0, 11, 14)

    asm.add_imm(14, 14, 1)
    asm.cmp_imm(14, 6)
    asm.b_cond("lo", "_k3_tau_dp_loop")

    # Inner loop: x12 = bi (0..4)
    asm.movz(12, 0)
    asm.label("_k3_beta_loop")
    asm.add_imm(9, 19, 1104)  # beta_grid
    asm.ldr_d_reg(8, 9, 12)  # d8 = beta
    asm.ldr_d_lit(9, "c_one")
    asm.fsub_d(9, 9, 8)  # d9 = 1 - beta

    # Broadcast dp_nib[0..5] -> v16..v21, dp_ib[0..5] = (1-beta)*dp_par[0..5] -> v22..v27!
    for s in range(6):
        asm.ldr_d(16 + s, 21, SCR_SWEEP_DP_NIB + s * 8)
        asm.dup_2d_lane0(16 + s, 16 + s)
        asm.ldr_d(22 + s, 21, SCR_SWEEP_DP_PAR + s * 8)
        asm.fmul_d(22 + s, 22 + s, 9)
        asm.dup_2d_lane0(22 + s, 22 + s)

    # Broadcast -thresh -> v28
    asm.ldr_d(28, 21, SCR_THRESH_NEG)
    asm.dup_2d_lane0(28, 28)

    # Set up pointers: x0..x5 = deve_c_basel[0..5], x6=D_nib, x7=D_ib, x8=T1, x9=ASSET
    asm.movz(10, 6)
    asm.mul(10, 10, 24)
    asm.mov_imm64(11, SCR_ARRAYS_OFF)
    asm.add(0, 21, 11)
    asm.add(0, 0, 10)  # deve_c_basel[0]
    for s in range(1, 6):
        asm.add(s, s - 1, 24)
    asm.movz(10, 12)
    asm.mul(10, 10, 24)
    asm.add(6, 28, 10)  # D_nib
    asm.add(7, 6, 24)  # D_ib
    asm.add(8, 7, 24)  # T1
    asm.add(9, 8, 24)  # ASSET

    # Note: d8 holds beta across the loop and is used in _k3_sweep_store; keep v8 untouched!
    # Free accumulators: v29/v31 (deve_sum A/B), v30/v9 (out_assets A/B), v14/v15 (ocnt A/B)
    asm.zero_q(29)  # sweep_deve_sum vec A
    asm.zero_q(30)  # sweep_outlier_assets vec A
    asm.zero_q(31)  # sweep_deve_sum vec B
    asm.zero_q(9)  # sweep_outlier_assets vec B
    asm.zero_q(14)  # sweep_outlier_cnt vec A
    asm.zero_q(15)  # sweep_outlier_cnt vec B
    asm.lsl_imm(15, 27, 3)  # n_even * 8

    # 2x-unrolled 4-bank NEON .2d loop (32 bytes/iter) with post-index LDP Q & NEON sub.2d
    asm.mov_imm64(10, ~31 & 0xFFFFFFFFFFFFFFFF)
    asm.and_reg(11, 15, 10)  # x11 = (n_even * 8) & ~31
    asm.cbz(11, "_k3_sweep_pair_check")

    asm.label("_k3_sweep_4x_loop")
    asm.ldp_q_post(10, 12, 6, 32)  # D_nib A, B
    asm.ldp_q_post(11, 13, 7, 32)  # D_ib A, B

    # Scenario 0..5 fused in registers across 4 banks simultaneously!
    asm.ldp_q_post(0, 4, 0, 32)
    asm.fmla_2d(0, 10, 16)
    asm.fmla_2d(4, 12, 16)
    asm.fmla_2d(0, 11, 22)
    asm.fmla_2d(4, 13, 22)
    for s in range(1, 6):
        asm.ldp_q_post(1, 5, s, 32)
        asm.fmla_2d(1, 10, 16 + s)
        asm.fmla_2d(5, 12, 16 + s)
        asm.fmla_2d(1, 11, 22 + s)
        asm.fmla_2d(5, 13, 22 + s)
        asm.fmin_2d(0, 0, 1)
        asm.fmin_2d(4, 4, 5)

    asm.fadd_2d(29, 29, 0)
    asm.fadd_2d(31, 31, 4)

    asm.ldp_q_post(2, 6, 8, 32)  # T1 A, B
    asm.fmul_2d(2, 2, 28)
    asm.fmul_2d(6, 6, 28)
    asm.fcmgt_2d(2, 2, 0)
    asm.fcmgt_2d(6, 6, 4)

    asm.ldp_q_post(3, 7, 9, 32)  # ASSET A, B
    asm.and_16b(3, 3, 2)
    asm.and_16b(7, 7, 6)
    asm.fadd_2d(30, 30, 3)
    asm.fadd_2d(9, 9, 7)

    asm.sub_2d(14, 14, 2)
    asm.sub_2d(15, 15, 6)

    asm.subs_imm(11, 11, 32)
    asm.b_cond("ne", "_k3_sweep_4x_loop")

    asm.fadd_2d(29, 29, 31)
    asm.fadd_2d(30, 30, 9)
    asm.add_2d(14, 14, 15)

    asm.label("_k3_sweep_pair_check")
    asm.tbz(22, 1, "_k3_sweep_tail")
    asm.ldr_q_post(10, 6, 16)
    asm.ldr_q_post(11, 7, 16)
    asm.ldr_q_post(12, 8, 16)
    asm.ldr_q_post(13, 9, 16)
    asm.ldr_q_post(0, 0, 16)
    asm.fmla_2d(0, 10, 16)
    asm.fmla_2d(0, 11, 22)
    for s in range(1, 6):
        asm.ldr_q_post(1, s, 16)
        asm.fmla_2d(1, 10, 16 + s)
        asm.fmla_2d(1, 11, 22 + s)
        asm.fmin_2d(0, 0, 1)
    asm.fadd_2d(29, 29, 0)
    asm.fmul_2d(2, 12, 28)
    asm.fcmgt_2d(2, 2, 0)
    asm.and_16b(3, 13, 2)
    asm.fadd_2d(30, 30, 3)
    asm.sub_2d(14, 14, 2)

    asm.label("_k3_sweep_tail")
    asm.faddp_d_2d(29, 29)
    asm.faddp_d_2d(30, 30)
    asm.umov_x_d(16, 14, 0)
    asm.umov_x_d(17, 14, 1)
    asm.add(16, 16, 17)
    asm.tbz(22, 0, "_k3_sweep_store")

    # Odd final bank at current x0..x9 (offset n_even * 8, lane 0 only!)
    asm.ldr_q(10, 6, 0)
    asm.ldr_q(11, 7, 0)
    asm.ldr_q(12, 8, 0)
    asm.ldr_q(13, 9, 0)
    asm.ldr_q(0, 0, 0)
    asm.fmla_2d(0, 10, 16)
    asm.fmla_2d(0, 11, 22)
    for s in range(1, 6):
        asm.ldr_q(1, s, 0)
        asm.fmla_2d(1, 10, 16 + s)
        asm.fmla_2d(1, 11, 22 + s)
        asm.fmin_2d(0, 0, 1)
    asm.fadd_d(29, 29, 0)
    asm.fmul_d(2, 12, 28)
    asm.fcmp_d(0, 2)
    asm.b_cond("ge", "_k3_sweep_store")
    asm.add_imm(16, 16, 1)
    asm.fadd_d(30, 30, 13)

    asm.label("_k3_sweep_store")
    # idx = ti * 5 + bi -> x10
    asm.movz(10, 5)
    asm.madd(10, 13, 10, 12)

    asm.add_imm(11, 20, 848)  # sweep_deve_sum[25]
    asm.str_d_reg(29, 11, 10)
    asm.add_imm(11, 20, 1048)  # sweep_outlier_cnt[25] (u32)
    asm.str_w_reg(16, 11, 10)
    asm.add_imm(11, 20, 1152)  # sweep_outlier_assets[25]
    asm.str_d_reg(30, 11, 10)

    # Sweep Parallel Up & Parallel Down 12m NII (exact closed form from g0_sum, g1_sum, dib_sum)
    asm.ldr_d(0, 21, SCR_G0_SUM)
    asm.ldr_d(1, 21, SCR_G1_SUM)
    asm.ldr_d(2, 21, SCR_DIB_SUM)
    asm.ldr_d_lit(3, "c_0875")
    asm.ldr_d_lit(4, "c_0375")
    asm.fmul_d(0, 0, 3)  # 0.875 * g0_sum
    asm.fmul_d(1, 1, 4)  # 0.375 * g1_sum
    asm.fmul_d(2, 2, 8)  # beta * dib_sum (d8 = beta)

    # Par Up (s=0)
    asm.ldr_d(5, 21, SCR_DR_EFF_B0)
    asm.ldr_d(6, 21, SCR_DR_EFF_B1)
    asm.ldr_d(7, 21, SCR_DR_EFF_BON)
    asm.fmul_d(5, 0, 5)
    asm.fmadd_d(5, 1, 6, 5)
    asm.fmsub_d(5, 2, 7, 5)  # d5 = 0.875*g0*dr0 + 0.375*g1*dr1 - beta*dib*dron
    asm.add_imm(11, 20, 1352)  # sweep_par_up_dnii[25]
    asm.str_d_reg(5, 11, 10)

    # Par Down (s=1)
    asm.ldr_d(5, 21, SCR_DR_EFF_B0 + 8)
    asm.ldr_d(6, 21, SCR_DR_EFF_B1 + 8)
    asm.ldr_d(7, 21, SCR_DR_EFF_BON + 8)
    asm.fmul_d(5, 0, 5)
    asm.fmadd_d(5, 1, 6, 5)
    asm.fmsub_d(5, 2, 7, 5)
    asm.add_imm(11, 20, 1552)  # sweep_par_dn_dnii[25]
    asm.str_d_reg(5, 11, 10)

    asm.add_imm(12, 12, 1)
    asm.cmp_imm(12, 5)
    asm.b_cond("lo", "_k3_beta_loop")

    asm.add_imm(13, 13, 1)
    asm.cmp_imm(13, 5)
    asm.b_cond("lo", "_k3_tau_loop")

    # =========================================================================
    # STOP HARDWARE TIMER & FILL OUTPUT BINARY HEADER
    # =========================================================================
    asm.isb()
    asm.mrs_cntvct(10)
    asm.ldr_x(9, 21, SCR_T0_TICKS)
    asm.sub(11, 10, 9)  # x11 = compute_ticks
    asm.ldr_x(12, 21, SCR_CNTFRQ)  # x12 = cntfrq_hz
    asm.str_x(11, 21, SCR_T1_TICKS)  # save compute_ticks

    asm.mov_imm64(9, 0x4F525249)  # "IRRO"
    asm.str_w(9, 20, 0)
    asm.movz(9, 1)
    asm.str_w(9, 20, 4)
    asm.str_w(22, 20, 8)  # n_banks
    asm.str_w(23, 20, 12)  # n_pad
    asm.movz(9, 56)
    asm.str_w(9, 20, 16)
    asm.movz(9, 5)
    asm.str_w(9, 20, 20)
    asm.str_w(9, 20, 24)
    asm.str_x(12, 20, 40)  # cntfrq_hz
    asm.str_x(11, 20, 48)  # compute_ticks

    # =========================================================================
    # WRITE OUTPUT FILE (partial-write-safe loop, exit 7 on error)
    # =========================================================================
    asm.mov(0, 25)  # out_path
    asm.movz(1, O_WRONLY_CREAT_TRUNC)
    asm.movz(2, FILE_MODE_644)
    asm.movz(16, SYS_OPEN)
    asm.svc(0x80)
    asm.b_cond("cc", "_out_open_ok")
    emit_exit(asm, 7)

    asm.label("_out_open_ok")
    asm.mov(14, 0)  # out_fd
    asm.mov(12, 20)  # cur_ptr
    asm.mov(13, 26)  # rem_bytes

    asm.label("_out_write_loop")
    asm.cbz(13, "_out_write_done")
    asm.mov(0, 14)
    asm.mov(1, 12)
    asm.mov(2, 13)
    asm.movz(16, SYS_WRITE)
    asm.svc(0x80)
    asm.b_cond("cc", "_out_w_ok")
    emit_exit(asm, 7)
    asm.label("_out_w_ok")
    asm.cbnz(0, "_out_w_nz")
    emit_exit(asm, 7)
    asm.label("_out_w_nz")
    asm.add(12, 12, 0)
    asm.sub(13, 13, 0)
    asm.b("_out_write_loop")

    asm.label("_out_write_done")
    asm.mov(0, 14)
    asm.movz(16, SYS_CLOSE)
    asm.svc(0x80)

    # =========================================================================
    # STDOUT TELEMETRY (OVERFLOW-SAFE ns CONVERSION, ZERO LIBC!)
    # =========================================================================
    # Overflow-safe ns = (ticks / freq) * 1e9 + ((ticks % freq) * 1e9) / freq
    asm.ldr_x(19, 21, SCR_CNTFRQ)  # freq
    asm.ldr_x(24, 21, SCR_T1_TICKS)  # ticks
    asm.mov_imm64(25, 1_000_000_000)
    asm.udiv(26, 24, 19)  # q = ticks / freq
    asm.msub(27, 26, 19, 24)  # r = ticks - q * freq
    asm.mul(26, 26, 25)  # q * 1e9
    asm.mul(27, 27, 25)  # r * 1e9 (< 2.4e16 << 2^64)
    asm.udiv(27, 27, 19)  # (r * 1e9) / freq
    asm.add(26, 26, 27)  # x26 = compute_ns

    emit_write_lit(asm, "s_freq", b"CNTFRQ_HZ=")
    asm.mov(0, 19)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_ticks", b"\nCOMPUTE_TICKS=")
    asm.mov(0, 24)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_ns", b"\nCOMPUTE_NS=")
    asm.mov(0, 26)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_nb", b"\nN_BANKS=")
    asm.mov(0, 22)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_oa", b"\nOUTLIER_ADVERSE=")
    asm.ldr_w(0, 20, 28)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_oabs", b"\nOUTLIER_ABS=")
    asm.ldr_w(0, 20, 32)
    asm.bl("_print_u64")
    emit_write_lit(asm, "s_nl", b"\n")

    emit_exit(asm, 0)

    # =========================================================================
    # ERROR EXITS & HELPER SUBROUTINES
    # =========================================================================
    asm.label("_err_header")
    emit_exit(asm, 3)

    asm.label("_err_nonfinite")
    emit_exit(asm, 4)

    emit_print_u64_fn(asm)
    emit_exp_f64_fn(asm)
    emit_phi_f64_fn(asm)
    emit_conv_f64_fn(asm)
    emit_basel6_shocks_fn(asm)

    machine_bytes, code_len = asm.finalize()
    info = emit_macho_arm64(machine_bytes, code_len, out_path, identifier="irrbb_arm64")
    return info


def main() -> None:
    out_path = ROOT / "dist" / "irrbb_arm64"
    info = build_irrbb_binary(out_path)
    print(
        f"[build] Emitted {info['binary']}: {info['total_bytes']:,} bytes "
        f"(code={info['code_bytes']:,} B / {info['instruction_count']} insns, "
        f"rodata={info['rodata_bytes']:,} B, sha256={info['sha256'][:16]}...)"
    )
    if info["total_bytes"] > 65536:
        raise SystemExit(f"FAIL: binary exceeds 65,536 B budget: {info['total_bytes']} B")


if __name__ == "__main__":
    main()
