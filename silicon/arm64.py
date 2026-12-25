"""Pure-Python raw AArch64 + 128-bit NEON FP64 machine-code instruction encoder.

Zero external compiler, zero assembler, zero linker: emits raw 32-bit little-endian
AArch64 instruction words with strict register guards (forbids x18 platform register
and guards SP vs XZR usage) and two-pass branch/PC-relative literal resolution.
"""

from __future__ import annotations

import struct
from collections.abc import Callable

SP = 31
XZR = 31
FP = 29
LR = 30

COND = {
    "eq": 0x0,
    "ne": 0x1,
    "cs": 0x2,
    "hs": 0x2,
    "cc": 0x3,
    "lo": 0x3,
    "mi": 0x4,
    "pl": 0x5,
    "vs": 0x6,
    "vc": 0x7,
    "hi": 0x8,
    "ls": 0x9,
    "ge": 0xA,
    "lt": 0xB,
    "gt": 0xC,
    "le": 0xD,
    "al": 0xE,
}


def _gpr(r: int, *, allow_sp_or_zr: bool = False) -> int:
    """Validate general-purpose register; strictly forbids x18 (macOS platform register)."""
    if r == 18:
        raise ValueError("x18 is reserved on macOS Apple Silicon and forbidden")
    hi = 31 if allow_sp_or_zr else 30
    if not (0 <= r <= hi):
        raise ValueError(f"Invalid GPR index {r} (allow_sp_or_zr={allow_sp_or_zr})")
    return r & 0x1F


def _vreg(v: int) -> int:
    if not (0 <= v <= 31):
        raise ValueError(f"Invalid FP/NEON register index {v}")
    return v & 0x1F


class Arm64Asm:
    """Two-pass raw 32-bit AArch64 & NEON machine-code builder."""

    def __init__(self) -> None:
        self.words: list[int] = []
        self.labels: dict[str, int] = {}
        self._fixups: list[tuple[int, str, Callable[[int], int]]] = []
        self.rodata: bytearray = bytearray()
        self._rodata_labels: dict[str, int] = {}

    @property
    def pc_offset(self) -> int:
        return len(self.words) * 4

    def emit(self, word: int) -> None:
        self.words.append(word & 0xFFFFFFFF)

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = len(self.words) * 4

    def add_rodata(self, name: str, data: bytes, align: int = 8) -> str:
        if name in self._rodata_labels:
            return name
        pad = (align - (len(self.rodata) % align)) % align
        self.rodata.extend(b"\x00" * pad)
        self._rodata_labels[name] = len(self.rodata)
        self.rodata.extend(data)
        return name

    def add_f64(self, name: str, val: float) -> str:
        return self.add_rodata(name, struct.pack("<d", val), align=8)

    def add_u64(self, name: str, val: int) -> str:
        return self.add_rodata(name, struct.pack("<Q", val & 0xFFFFFFFFFFFFFFFF), align=8)

    # ---------------- Moves & Immediates ----------------

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xD2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gpr(rd))

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0xF2800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gpr(rd))

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        hw = shift // 16
        self.emit(0x92800000 | (hw << 21) | ((imm16 & 0xFFFF) << 5) | _gpr(rd))

    def mov_imm64(self, rd: int, val: int) -> None:
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        chunks = [(u >> s) & 0xFFFF for s in (0, 16, 32, 48)]
        first = True
        for idx, c in enumerate(chunks):
            if c != 0:
                if first:
                    self.movz(rd, c, idx * 16)
                    first = False
                else:
                    self.movk(rd, c, idx * 16)

    def mov(self, rd: int, rm: int) -> None:
        """Register-to-register move: ORR Xd, XZR, Xm (forbids SP/XZR misuse)."""
        self.emit(0xAA0003E0 | (_gpr(rm) << 16) | _gpr(rd))

    def mov_sp(self, rd: int, rn: int) -> None:
        """Move involving SP via ADD Xd, Xn, #0."""
        self.add_imm(rd, rn, 0)

    # ---------------- Integer Arithmetic & Logic ----------------

    def add_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 <= 0xFFF
        sh = 1 if shift12 else 0
        self.emit(
            0x91000000
            | (sh << 22)
            | (imm12 << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _gpr(rd, allow_sp_or_zr=True)
        )

    def sub_imm(self, rd: int, rn: int, imm12: int, shift12: bool = False) -> None:
        assert 0 <= imm12 <= 0xFFF
        sh = 1 if shift12 else 0
        self.emit(
            0xD1000000
            | (sh << 22)
            | (imm12 << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _gpr(rd, allow_sp_or_zr=True)
        )

    def subs_imm(self, rd: int, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF1000000 | (imm12 << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def cmp_imm(self, rn: int, imm12: int) -> None:
        assert 0 <= imm12 <= 0xFFF
        self.emit(0xF100001F | (imm12 << 10) | (_gpr(rn) << 5))

    def add(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0x8B000000 | (_gpr(rm) << 16) | (lsl << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def sub(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl <= 63
        self.emit(0xCB000000 | (_gpr(rm) << 16) | (lsl << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def cmp(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | (_gpr(rm) << 16) | (_gpr(rn) << 5))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _gpr(rd))

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B008000 | (_gpr(rm) << 16) | (_gpr(ra) << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (_gpr(rm) << 16) | (_gpr(ra) << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _gpr(rd))

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _gpr(rd))

    def orr_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0xAA000000 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _gpr(rd))

    def lsl_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        immr = (-shift) & 63
        imms = 63 - shift
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def lsr_imm(self, rd: int, rn: int, shift: int) -> None:
        assert 1 <= shift <= 63
        self.emit(0xD340FC00 | (shift << 16) | (_gpr(rn) << 5) | _gpr(rd))

    def ubfx(self, rd: int, rn: int, lsb: int, width: int) -> None:
        assert 0 <= lsb < 64 and 1 <= width <= 64 - lsb
        immr = lsb
        imms = lsb + width - 1
        self.emit(0xD3400000 | (immr << 16) | (imms << 10) | (_gpr(rn) << 5) | _gpr(rd))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        c = COND[cond]
        self.emit(0x9A800000 | (_gpr(rm) << 16) | (c << 12) | (_gpr(rn) << 5) | _gpr(rd))

    def cinc(self, rd: int, rn: int, cond: str) -> None:
        # CINC Xd, Xn, cond == CSINC Xd, Xn, Xn, invert(cond)
        c = COND[cond] ^ 1
        self.emit(0x9A800400 | (_gpr(rn) << 16) | (c << 12) | (_gpr(rn) << 5) | _gpr(rd))

    # ---------------- Memory Loads & Stores (GPR) ----------------

    def ldr_x(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xF9400000 | ((imm_bytes // 8) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def str_x(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xF9000000 | ((imm_bytes // 8) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def ldr_x_post(self, rt: int, rn: int, simm9: int) -> None:
        assert -256 <= simm9 <= 255
        self.emit(0xF8400400 | ((simm9 & 0x1FF) << 12) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def ldr_w(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) <= 0xFFF
        self.emit(0xB9400000 | ((imm_bytes // 4) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def str_w(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 4 == 0 and (imm_bytes // 4) <= 0xFFF
        self.emit(0xB9000000 | ((imm_bytes // 4) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def str_w_reg(self, rt: int, rn: int, rm: int) -> None:
        """STR Wt, [Xn, Xm, LSL #2]"""
        self.emit(0xB8207800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _gpr(rt))

    def strb(self, rt: int, rn: int, imm_bytes: int = 0) -> None:
        assert 0 <= imm_bytes <= 0xFFF
        self.emit(0x39000000 | (imm_bytes << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _gpr(rt))

    def stp_pre(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(
            0xA9800000
            | (imm7 << 15)
            | (_gpr(rt2) << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _gpr(rt1)
        )

    def ldp_post(self, rt1: int, rt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(
            0xA8C00000
            | (imm7 << 15)
            | (_gpr(rt2) << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _gpr(rt1)
        )

    def stp_d_pre(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(
            0x6D800000
            | (imm7 << 15)
            | (_vreg(dt2) << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _vreg(dt1)
        )

    def ldp_d_post(self, dt1: int, dt2: int, rn: int, simm_bytes: int) -> None:
        assert simm_bytes % 8 == 0 and -512 <= simm_bytes <= 504
        imm7 = (simm_bytes // 8) & 0x7F
        self.emit(
            0x6CC00000
            | (imm7 << 15)
            | (_vreg(dt2) << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _vreg(dt1)
        )

    # ---------------- Branches & PC-Relative ----------------

    def _add_fixup(self, target: str, encoder: Callable[[int], int]) -> None:
        idx = len(self.words)
        self.words.append(0)
        self._fixups.append((idx, target, encoder))

    def b(self, target: str) -> None:
        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27)
            return 0x14000000 | ((delta // 4) & 0x03FFFFFF)

        self._add_fixup(target, enc)

    def bl(self, target: str) -> None:
        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27)
            return 0x94000000 | ((delta // 4) & 0x03FFFFFF)

        self._add_fixup(target, enc)

    def b_cond(self, cond: str, target: str) -> None:
        c = COND[cond]

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
            return 0x54000000 | (((delta // 4) & 0x7FFFF) << 5) | c

        self._add_fixup(target, enc)

    def cbz(self, rt: int, target: str) -> None:
        r = _gpr(rt)

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
            return 0xB4000000 | (((delta // 4) & 0x7FFFF) << 5) | r

        self._add_fixup(target, enc)

    def cbnz(self, rt: int, target: str) -> None:
        r = _gpr(rt)

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
            return 0xB5000000 | (((delta // 4) & 0x7FFFF) << 5) | r

        self._add_fixup(target, enc)

    def tbz(self, rt: int, bit: int, target: str) -> None:
        r = _gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15)
            return 0x36000000 | (b5 << 31) | (b40 << 19) | (((delta // 4) & 0x3FFF) << 5) | r

        self._add_fixup(target, enc)

    def tbnz(self, rt: int, bit: int, target: str) -> None:
        r = _gpr(rt)
        b5 = (bit >> 5) & 1
        b40 = bit & 0x1F

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 15) <= delta < (1 << 15)
            return 0x37000000 | (b5 << 31) | (b40 << 19) | (((delta // 4) & 0x3FFF) << 5) | r

        self._add_fixup(target, enc)

    def adr(self, rd: int, target: str) -> None:
        r = _gpr(rd)

        def enc(delta: int) -> int:
            assert -(1 << 20) <= delta < (1 << 20)
            immlo = delta & 0x3
            immhi = (delta >> 2) & 0x7FFFF
            return 0x10000000 | (immlo << 29) | (immhi << 5) | r

        self._add_fixup(target, enc)

    def ldr_d_lit(self, dt: int, target: str) -> None:
        d = _vreg(dt)

        def enc(delta: int) -> int:
            assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
            return 0x5C000000 | (((delta // 4) & 0x7FFFF) << 5) | d

        self._add_fixup(target, enc)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    def isb(self) -> None:
        self.emit(0xD5033FDF)

    def mrs_cntfrq(self, rd: int) -> None:
        self.emit(0xD53BE000 | _gpr(rd))

    def mrs_cntvct(self, rd: int) -> None:
        self.emit(0xD53BE040 | _gpr(rd))

    # ---------------- Scalar FP64 ----------------

    def ldr_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xFD400000 | ((imm_bytes // 8) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _vreg(dt))

    def str_d(self, dt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 8 == 0 and (imm_bytes // 8) <= 0xFFF
        self.emit(0xFD000000 | ((imm_bytes // 8) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _vreg(dt))

    def ldr_d_reg(self, dt: int, rn: int, rm: int) -> None:
        """LDR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC607800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _vreg(dt))

    def str_d_reg(self, dt: int, rn: int, rm: int) -> None:
        """STR Dt, [Xn, Xm, LSL #3]"""
        self.emit(0xFC207800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _vreg(dt))

    def fmov_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E604000 | (_vreg(dn) << 5) | _vreg(dd))

    def fmov_x_d(self, rd: int, dn: int) -> None:
        self.emit(0x9E660000 | (_vreg(dn) << 5) | _gpr(rd))

    def fmov_d_x(self, dd: int, rn: int) -> None:
        self.emit(0x9E670000 | (_gpr(rn) << 5) | _vreg(dd))

    def scvtf_d_x(self, dd: int, rn: int) -> None:
        self.emit(0x9E620000 | (_gpr(rn) << 5) | _vreg(dd))

    def fcvtns_x_d(self, rd: int, dn: int) -> None:
        self.emit(0x9E640000 | (_vreg(dn) << 5) | _gpr(rd))

    def fadd_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E602800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fsub_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E603800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fmul_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E600800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fdiv_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E601800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fmadd_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        self.emit(0x1F400000 | (_vreg(dm) << 16) | (_vreg(da) << 10) | (_vreg(dn) << 5) | _vreg(dd))

    def fmsub_d(self, dd: int, dn: int, dm: int, da: int) -> None:
        self.emit(0x1F408000 | (_vreg(dm) << 16) | (_vreg(da) << 10) | (_vreg(dn) << 5) | _vreg(dd))

    def fabs_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E60C000 | (_vreg(dn) << 5) | _vreg(dd))

    def fneg_d(self, dd: int, dn: int) -> None:
        self.emit(0x1E614000 | (_vreg(dn) << 5) | _vreg(dd))

    def fmax_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E604800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fmin_d(self, dd: int, dn: int, dm: int) -> None:
        self.emit(0x1E605800 | (_vreg(dm) << 16) | (_vreg(dn) << 5) | _vreg(dd))

    def fcmp_d(self, dn: int, dm: int) -> None:
        self.emit(0x1E602000 | (_vreg(dm) << 16) | (_vreg(dn) << 5))

    def fcmp_d_zero(self, dn: int) -> None:
        self.emit(0x1E602008 | (_vreg(dn) << 5))

    def fcsel_d(self, dd: int, dn: int, dm: int, cond: str) -> None:
        c = COND[cond]
        self.emit(0x1E600C00 | (_vreg(dm) << 16) | (c << 12) | (_vreg(dn) << 5) | _vreg(dd))

    # ---------------- 128-bit NEON `.2d` SIMD ----------------

    def ldr_q(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) <= 0xFFF
        self.emit(0x3DC00000 | ((imm_bytes // 16) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _vreg(vt))

    def str_q(self, vt: int, rn: int, imm_bytes: int = 0) -> None:
        assert imm_bytes >= 0 and imm_bytes % 16 == 0 and (imm_bytes // 16) <= 0xFFF
        self.emit(0x3D800000 | ((imm_bytes // 16) << 10) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _vreg(vt))

    def ldr_q_post(self, vt: int, rn: int, simm9: int) -> None:
        """LDR Qt, [Xn], #simm9 (post-index 128-bit load)."""
        assert -256 <= simm9 <= 255
        self.emit(0x3CC00400 | ((simm9 & 0x1FF) << 12) | (_gpr(rn, allow_sp_or_zr=True) << 5) | _vreg(vt))

    def ldp_q_post(self, vt1: int, vt2: int, rn: int, simm_bytes: int) -> None:
        """LDP Qt1, Qt2, [Xn], #simm (post-index 256-bit pair load)."""
        assert simm_bytes % 16 == 0 and -1024 <= simm_bytes <= 1008
        imm7 = (simm_bytes // 16) & 0x7F
        self.emit(
            0xACC00000
            | (imm7 << 15)
            | (_vreg(vt2) << 10)
            | (_gpr(rn, allow_sp_or_zr=True) << 5)
            | _vreg(vt1)
        )

    def ldr_q_reg(self, vt: int, rn: int, rm: int) -> None:
        """LDR Qt, [Xn, Xm] (byte offset in Xm)."""
        self.emit(0x3CE06800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _vreg(vt))

    def str_q_reg(self, vt: int, rn: int, rm: int) -> None:
        """STR Qt, [Xn, Xm] (byte offset in Xm)."""
        self.emit(0x3CA06800 | (_gpr(rm) << 16) | (_gpr(rn) << 5) | _vreg(vt))

    def dup_2d_lane0(self, vd: int, vn: int) -> None:
        """DUP Vd.2D, Vn.D[0]"""
        self.emit(0x4E080400 | (_vreg(vn) << 5) | _vreg(vd))

    def dup_2d_gpr(self, vd: int, rn: int) -> None:
        """DUP Vd.2D, Xn"""
        self.emit(0x4E080C00 | (_gpr(rn) << 5) | _vreg(vd))

    def mov_16b(self, vd: int, vn: int) -> None:
        """MOV Vd.16B, Vn.16B (ORR)"""
        self.emit(0x4EA01C00 | (_vreg(vn) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def zero_q(self, vd: int) -> None:
        """MOVI Vd.2D, #0 (dependency-breaking Apple Silicon zero idiom; avoids eor.16b stall)."""
        self.emit(0x6F00E400 | _vreg(vd))

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        """ADD Vd.2D, Vn.2D, Vm.2D (64-bit integer lane add)."""
        self.emit(0x4EE08400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def sub_2d(self, vd: int, vn: int, vm: int) -> None:
        """SUB Vd.2D, Vn.2D, Vm.2D (64-bit integer lane subtract)."""
        self.emit(0x6EE08400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60D400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0D400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60DC00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x6E60FC00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60CC00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0CC00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fmin_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE0F400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fabs_2d(self, vd: int, vn: int) -> None:
        self.emit(0x4EE0F800 | (_vreg(vn) << 5) | _vreg(vd))

    def faddp_d_2d(self, dd: int, vn: int) -> None:
        """FADDP Dd, Vn.2D"""
        self.emit(0x7E70D800 | (_vreg(vn) << 5) | _vreg(dd))

    def fcmgt_2d(self, vd: int, vn: int, vm: int) -> None:
        """FCMGT Vd.2D, Vn.2D, Vm.2D (all-1s where Vn > Vm)"""
        self.emit(0x6EE0E400 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def fcmgt_2d_zero(self, vd: int, vn: int) -> None:
        """FCMGT Vd.2D, Vn.2D, #0.0"""
        self.emit(0x4EE0C800 | (_vreg(vn) << 5) | _vreg(vd))

    def bsl_16b(self, vd: int, vn: int, vm: int) -> None:
        """BSL Vd.16B, Vn.16B, Vm.16B (select Vn where Vd bit=1 else Vm)"""
        self.emit(0x6E601C00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def and_16b(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E201C00 | (_vreg(vm) << 16) | (_vreg(vn) << 5) | _vreg(vd))

    def umov_x_d(self, rd: int, vn: int, lane: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E003C00 | (imm5 << 16) | (_vreg(vn) << 5) | _gpr(rd))

    def ins_d_x(self, vd: int, lane: int, rn: int) -> None:
        assert lane in (0, 1)
        imm5 = 0x08 if lane == 0 else 0x18
        self.emit(0x4E001C00 | (imm5 << 16) | (_gpr(rn) << 5) | _vreg(vd))

    # ---------------- Finalization ----------------

    def finalize(self) -> tuple[bytes, int]:
        """Resolve all branch/literal fixups and return (code_and_rodata_bytes, code_len)."""
        # Align rodata start to 16 bytes after code
        while (len(self.words) * 4) % 16 != 0:
            self.emit(0xD503201F)  # NOP
        code_len = len(self.words) * 4

        all_labels = dict(self.labels)
        for name, ro_off in self._rodata_labels.items():
            if name in all_labels:
                raise ValueError(f"Label collision between code and rodata: {name}")
            all_labels[name] = code_len + ro_off

        resolved = list(self.words)
        for idx, target, encoder in self._fixups:
            if target not in all_labels:
                raise KeyError(f"Unresolved label: {target}")
            pc = idx * 4
            delta = all_labels[target] - pc
            resolved[idx] = encoder(delta) & 0xFFFFFFFF

        code_bytes = struct.pack(f"<{len(resolved)}I", *resolved)
        return code_bytes + bytes(self.rodata), code_len
