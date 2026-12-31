"""Zero-dependency AArch64 + Apple Silicon NEON SIMD machine-code assembler.

Encodes 32-bit ARM64 instructions directly to bytes, supporting labels, PC-relative
branches, a read-only FP64/int64 constant pool, and 128-bit NEON FP64 vector ops
(fmla.2d, fmls.2d, fadd.2d, fsub.2d, fmul.2d, fdiv.2d, ld1, st1, dup.2d, faddp).
"""

from __future__ import annotations

import struct

# Condition codes
COND = {
    "eq": 0x0, "ne": 0x1, "cs": 0x2, "hs": 0x2, "cc": 0x3, "lo": 0x3,
    "mi": 0x4, "pl": 0x5, "vs": 0x6, "vc": 0x7,
    "hi": 0x8, "ls": 0x9, "ge": 0xA, "lt": 0xB, "gt": 0xC, "le": 0xD, "al": 0xE,
}

# Register aliases
XZR = 31
SP = 31
FP = 29
LR = 30


class Arm64Asm:
    """Minimal, deterministic AArch64 + NEON assembler with two-pass label fixups."""

    def __init__(self) -> None:
        self.insns: list[int] = []
        self.labels: dict[str, int] = {}  # label -> byte offset in code
        self.fixups: list[tuple[int, str, str, int]] = []  # (idx, kind, label, extra)
        self.const_f64: dict[int, str] = {}  # u64 bits -> label
        self.const_order: list[tuple[str, bytes]] = []  # (label, 8-byte aligned payload)
        self._uid = 0

    def new_label(self, prefix: str = "L") -> str:
        self._uid += 1
        return f".{prefix}_{self._uid}"

    def pos(self) -> int:
        return len(self.insns) * 4

    def label(self, name: str) -> None:
        if name in self.labels:
            raise ValueError(f"Duplicate label: {name}")
        self.labels[name] = self.pos()

    def emit(self, word: int) -> None:
        self.insns.append(word & 0xFFFFFFFF)

    def add_const_f64(self, value: float) -> str:
        bits = struct.unpack("<Q", struct.pack("<d", float(value)))[0]
        if bits not in self.const_f64:
            lbl = f".cf64_{len(self.const_order)}"
            self.const_f64[bits] = lbl
            self.const_order.append((lbl, struct.pack("<Q", bits)))
        return self.const_f64[bits]

    def add_const_table_f64(self, name: str, values: tuple[float, ...] | list[float]) -> str:
        lbl = f".tbl_{name}"
        payload = b"".join(struct.pack("<d", float(v)) for v in values)
        self.const_order.append((lbl, payload))
        return lbl

    # ---------------- Integer & Address Instructions ----------------

    def movz(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0xD2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movk(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0xF2800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def movn(self, rd: int, imm16: int, shift: int = 0) -> None:
        assert shift in (0, 16, 32, 48)
        self.emit(0x92800000 | ((shift // 16) << 21) | ((imm16 & 0xFFFF) << 5) | rd)

    def mov_imm64(self, rd: int, val: int) -> None:
        u = val & 0xFFFFFFFFFFFFFFFF
        if u == 0:
            self.movz(rd, 0, 0)
            return
        if val < 0 and (~u & 0xFFFFFFFFFFFF0000) == 0:
            self.movn(rd, (~u) & 0xFFFF, 0)
            return
        first = True
        for shift in (0, 16, 32, 48):
            chunk = (u >> shift) & 0xFFFF
            if chunk != 0:
                if first:
                    self.movz(rd, chunk, shift)
                    first = False
                else:
                    self.movk(rd, chunk, shift)

    def mov(self, rd: int, rm: int) -> None:
        # ORR Xd, XZR, Xm
        self.emit(0xAA0003E0 | (rm << 16) | rd)

    def mov_sp(self, rd: int, rn: int) -> None:
        # ADD Xd, Xn, #0 (valid for SP as rd or rn)
        self.emit(0x91000000 | (rn << 5) | rd)

    def add_imm(self, rd: int, rn: int, imm: int) -> None:
        if 0 <= imm < 4096:
            self.emit(0x91000000 | (imm << 10) | (rn << 5) | rd)
        elif imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) < 4096:
            self.emit(0x91400000 | ((imm >> 12) << 10) | (rn << 5) | rd)
        else:
            raise ValueError(f"add_imm out of range: {imm}")

    def sub_imm(self, rd: int, rn: int, imm: int) -> None:
        if 0 <= imm < 4096:
            self.emit(0xD1000000 | (imm << 10) | (rn << 5) | rd)
        elif imm > 0 and (imm & 0xFFF) == 0 and (imm >> 12) < 4096:
            self.emit(0xD1400000 | ((imm >> 12) << 10) | (rn << 5) | rd)
        else:
            raise ValueError(f"sub_imm out of range: {imm}")

    def cmp_imm(self, rn: int, imm: int) -> None:
        assert 0 <= imm < 4096
        self.emit(0xF100001F | (imm << 10) | (rn << 5))

    def cmn_imm(self, rn: int, imm: int) -> None:
        assert 0 <= imm < 4096
        self.emit(0xB100001F | (imm << 10) | (rn << 5))

    def add(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0x8B000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def sub(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCB000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def neg(self, rd: int, rm: int) -> None:
        self.sub(rd, XZR, rm)

    def cmp(self, rn: int, rm: int) -> None:
        self.emit(0xEB00001F | (rm << 16) | (rn << 5))

    def mul(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9B007C00 | (rm << 16) | (rn << 5) | rd)

    def madd(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B000000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def msub(self, rd: int, rn: int, rm: int, ra: int) -> None:
        self.emit(0x9B008000 | (rm << 16) | (ra << 10) | (rn << 5) | rd)

    def sdiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00C00 | (rm << 16) | (rn << 5) | rd)

    def udiv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC00800 | (rm << 16) | (rn << 5) | rd)

    def lsl_imm(self, rd: int, rn: int, amt: int) -> None:
        assert 1 <= amt <= 63
        self.emit(0xD3400000 | (((64 - amt) & 63) << 16) | ((63 - amt) << 10) | (rn << 5) | rd)

    def lsr_imm(self, rd: int, rn: int, amt: int) -> None:
        assert 1 <= amt <= 63
        self.emit(0xD340FC00 | (amt << 16) | (rn << 5) | rd)

    def asr_imm(self, rd: int, rn: int, amt: int) -> None:
        assert 1 <= amt <= 63
        self.emit(0x9340FC00 | (amt << 16) | (rn << 5) | rd)

    def lslv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC02000 | (rm << 16) | (rn << 5) | rd)

    def lsrv(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x9AC02400 | (rm << 16) | (rn << 5) | rd)

    def ror_imm(self, rd: int, rn: int, amt: int) -> None:
        assert 0 <= amt <= 63
        self.emit(0x93C00000 | (rn << 16) | (amt << 10) | (rn << 5) | rd)

    def eor(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xCA000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def orr(self, rd: int, rn: int, rm: int, lsl: int = 0) -> None:
        assert 0 <= lsl < 64
        self.emit(0xAA000000 | (rm << 16) | (lsl << 10) | (rn << 5) | rd)

    def and_reg(self, rd: int, rn: int, rm: int) -> None:
        self.emit(0x8A000000 | (rm << 16) | (rn << 5) | rd)

    def and_mask1(self, rd: int, rn: int) -> None:
        # AND Xd, Xn, #1
        self.emit(0x92400000 | (rn << 5) | rd)

    def bic_bit0(self, rd: int, rn: int) -> None:
        # AND Xd, Xn, #~1 (even count for 2-wide NEON loops)
        self.emit(0x927FF800 | (rn << 5) | rd)

    def tst_bit0(self, rn: int) -> None:
        # ANDS XZR, Xn, #1
        self.emit(0xF240001F | (rn << 5))

    def csel(self, rd: int, rn: int, rm: int, cond: str) -> None:
        c = COND[cond]
        self.emit(0x9A800000 | (rm << 16) | (c << 12) | (rn << 5) | rd)

    def sxtw(self, rd: int, rn: int) -> None:
        # SBFM Xd, Xn, #0, #31
        self.emit(0x93407C00 | (rn << 5) | rd)

    # ---------------- Memory Access ----------------

    def ldr_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9400000 | ((off // 8) << 10) | (rn << 5) | rt)

    def str_x(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xF9000000 | ((off // 8) << 10) | (rn << 5) | rt)

    def ldr_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9400000 | ((off // 4) << 10) | (rn << 5) | rt)

    def str_w(self, rt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 4 == 0 and (off // 4) < 4096
        self.emit(0xB9000000 | ((off // 4) << 10) | (rn << 5) | rt)

    def ldr_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD400000 | ((off // 8) << 10) | (rn << 5) | vt)

    def str_d(self, vt: int, rn: int, off: int = 0) -> None:
        assert off >= 0 and off % 8 == 0 and (off // 8) < 4096
        self.emit(0xFD000000 | ((off // 8) << 10) | (rn << 5) | vt)

    def ldr_d_idx(self, vt: int, rn: int, rm: int) -> None:
        # LDR Dt, [Xn, Xm, LSL #3]
        self.emit(0xFC607800 | (rm << 16) | (rn << 5) | vt)

    def str_d_idx(self, vt: int, rn: int, rm: int) -> None:
        # STR Dt, [Xn, Xm, LSL #3]
        self.emit(0xFC207800 | (rm << 16) | (rn << 5) | vt)

    def ldr_x_idx(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xF8607800 | (rm << 16) | (rn << 5) | rt)

    def str_x_idx(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xF8207800 | (rm << 16) | (rn << 5) | rt)

    def ldr_w_idx(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xB8607800 | (rm << 16) | (rn << 5) | rt)

    def str_w_idx(self, rt: int, rn: int, rm: int) -> None:
        self.emit(0xB8207800 | (rm << 16) | (rn << 5) | rt)

    def stp_x_pre(self, rt1: int, rt2: int, rn: int, simm: int) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0xA9800000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x_post(self, rt1: int, rt2: int, rn: int, simm: int) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0xA8C00000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def stp_x(self, rt1: int, rt2: int, rn: int, simm: int = 0) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0xA9000000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def ldp_x(self, rt1: int, rt2: int, rn: int, simm: int = 0) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0xA9400000 | (imm7 << 15) | (rt2 << 10) | (rn << 5) | rt1)

    def stp_d(self, vt1: int, vt2: int, rn: int, simm: int = 0) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0x6D000000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def ldp_d(self, vt1: int, vt2: int, rn: int, simm: int = 0) -> None:
        assert simm % 8 == 0 and -512 <= simm <= 504
        imm7 = (simm // 8) & 0x7F
        self.emit(0x6D400000 | (imm7 << 15) | (vt2 << 10) | (rn << 5) | vt1)

    def adr(self, rd: int, label: str) -> None:
        self.fixups.append((len(self.insns), "adr", label, rd))
        self.emit(0)

    def ldr_d_lit(self, vd: int, value: float) -> None:
        lbl = self.add_const_f64(value)
        self.fixups.append((len(self.insns), "ldr_d_lit", lbl, vd))
        self.emit(0)

    # ---------------- Scalar FP64 Instructions ----------------

    def fadd_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E602800 | (vm << 16) | (vn << 5) | vd)

    def fsub_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E603800 | (vm << 16) | (vn << 5) | vd)

    def fmul_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E600800 | (vm << 16) | (vn << 5) | vd)

    def fdiv_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E601800 | (vm << 16) | (vn << 5) | vd)

    def fmadd_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        # Vd = Va + Vn * Vm
        self.emit(0x1F400000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fmsub_d(self, vd: int, vn: int, vm: int, va: int) -> None:
        # Vd = Va - Vn * Vm
        self.emit(0x1F408000 | (vm << 16) | (va << 10) | (vn << 5) | vd)

    def fsqrt_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E61C000 | (vn << 5) | vd)

    def fneg_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E614000 | (vn << 5) | vd)

    def fabs_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E60C000 | (vn << 5) | vd)

    def fmov_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E604000 | (vn << 5) | vd)

    def fmov_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E670000 | (rn << 5) | vd)

    def fmov_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E660000 | (vn << 5) | rd)

    def scvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E620000 | (rn << 5) | vd)

    def ucvtf_d_x(self, vd: int, rn: int) -> None:
        self.emit(0x9E630000 | (rn << 5) | vd)

    def fcvtzs_x_d(self, rd: int, vn: int) -> None:
        self.emit(0x9E780000 | (vn << 5) | rd)

    def frintn_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E644000 | (vn << 5) | vd)

    def frintm_d(self, vd: int, vn: int) -> None:
        self.emit(0x1E654000 | (vn << 5) | vd)

    def fcmp_d(self, vn: int, vm: int) -> None:
        self.emit(0x1E602000 | (vm << 16) | (vn << 5))

    def fcmp_d_zero(self, vn: int) -> None:
        self.emit(0x1E602008 | (vn << 5))

    def fcsel_d(self, vd: int, vn: int, vm: int, cond: str) -> None:
        c = COND[cond]
        self.emit(0x1E600C00 | (vm << 16) | (c << 12) | (vn << 5) | vd)

    def fmax_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E604800 | (vm << 16) | (vn << 5) | vd)

    def fmin_d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x1E605800 | (vm << 16) | (vn << 5) | vd)

    # ---------------- NEON 128-bit FP64 Vector Instructions ----------------

    def ld1_2d(self, vt: int, rn: int) -> None:
        # LD1 {Vt.2D}, [Xn]
        self.emit(0x4C407800 | (rn << 5) | vt)

    def ld1_2d_post(self, vt: int, rn: int) -> None:
        # LD1 {Vt.2D}, [Xn], #16
        self.emit(0x4CDF7800 | (rn << 5) | vt)

    def st1_2d(self, vt: int, rn: int) -> None:
        # ST1 {Vt.2D}, [Xn]
        self.emit(0x4C007800 | (rn << 5) | vt)

    def st1_2d_post(self, vt: int, rn: int) -> None:
        # ST1 {Vt.2D}, [Xn], #16
        self.emit(0x4C9F7800 | (rn << 5) | vt)

    def ldr_q(self, vt: int, rn: int, offset: int) -> None:
        self.emit(0x3DC00000 | ((offset // 16) << 10) | (rn << 5) | vt)

    def str_q(self, vt: int, rn: int, offset: int) -> None:
        self.emit(0x3D800000 | ((offset // 16) << 10) | (rn << 5) | vt)

    def fmax_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4E60F400 | (vm << 16) | (vn << 5) | vd)

    def fmaxp_d(self, vd: int, vn: int) -> None:
        self.emit(0x7E70F800 | (vn << 5) | vd)

    def add_2d(self, vd: int, vn: int, vm: int) -> None:
        self.emit(0x4EE08400 | (vm << 16) | (vn << 5) | vd)

    def shl_2d(self, vd: int, vn: int, bits: int) -> None:
        self.emit(0x4F405400 | (bits << 16) | (vn << 5) | vd)

    def dup_2d_d1(self, vd: int, vn: int) -> None:
        self.emit(0x4E180400 | (vn << 5) | vd)

    def fadd_2d(self, vd: int, vn: int, vm: int) -> None:
        # FADD Vd.2D, Vn.2D, Vm.2D
        self.emit(0x4E60D400 | (vm << 16) | (vn << 5) | vd)

    def fsub_2d(self, vd: int, vn: int, vm: int) -> None:
        # FSUB Vd.2D, Vn.2D, Vm.2D
        self.emit(0x4EE0D400 | (vm << 16) | (vn << 5) | vd)

    def fmul_2d(self, vd: int, vn: int, vm: int) -> None:
        # FMUL Vd.2D, Vn.2D, Vm.2D
        self.emit(0x6E60DC00 | (vm << 16) | (vn << 5) | vd)

    def fdiv_2d(self, vd: int, vn: int, vm: int) -> None:
        # FDIV Vd.2D, Vn.2D, Vm.2D
        self.emit(0x6E60FC00 | (vm << 16) | (vn << 5) | vd)

    def fmla_2d(self, vd: int, vn: int, vm: int) -> None:
        # FMLA Vd.2D, Vn.2D, Vm.2D  (Vd += Vn * Vm)
        self.emit(0x4E60CC00 | (vm << 16) | (vn << 5) | vd)

    def fmls_2d(self, vd: int, vn: int, vm: int) -> None:
        # FMLS Vd.2D, Vn.2D, Vm.2D  (Vd -= Vn * Vm)
        self.emit(0x4EE0CC00 | (vm << 16) | (vn << 5) | vd)

    def fsqrt_2d(self, vd: int, vn: int) -> None:
        # FSQRT Vd.2D, Vn.2D
        self.emit(0x6EE1F800 | (vn << 5) | vd)

    def dup_2d_d0(self, vd: int, vn: int) -> None:
        # DUP Vd.2D, Vn.D[0]
        self.emit(0x4E080400 | (vn << 5) | vd)

    def faddp_d(self, vd: int, vn: int) -> None:
        # FADDP Dd, Vn.2D
        self.emit(0x7E70D800 | (vn << 5) | vd)

    def zero_v(self, vd: int) -> None:
        # EOR Vd.16B, Vd.16B, Vd.16B
        self.emit(0x6E201C00 | (vd << 16) | (vd << 5) | vd)

    # ---------------- Control Flow & Syscall ----------------

    def b(self, label: str) -> None:
        self.fixups.append((len(self.insns), "b", label, 0))
        self.emit(0)

    def bl(self, label: str) -> None:
        self.fixups.append((len(self.insns), "bl", label, 0))
        self.emit(0)

    def b_cond(self, cond: str, label: str) -> None:
        self.fixups.append((len(self.insns), "b_cond", label, COND[cond]))
        self.emit(0)

    def cbz(self, rn: int, label: str) -> None:
        self.fixups.append((len(self.insns), "cbz", label, rn))
        self.emit(0)

    def cbnz(self, rn: int, label: str) -> None:
        self.fixups.append((len(self.insns), "cbnz", label, rn))
        self.emit(0)

    def ret(self) -> None:
        self.emit(0xD65F03C0)

    def svc(self, imm16: int = 0x80) -> None:
        self.emit(0xD4000001 | ((imm16 & 0xFFFF) << 5))

    # ---------------- Structured Prologue / Epilogue Helpers ----------------

    def prologue(self, saved_x: tuple[int, ...] = (), saved_d: tuple[int, ...] = (), frame_bytes: int = 0) -> int:
        """Standard AAPCS64 frame prologue. Returns total stack allocation (16-byte aligned)."""
        # Always save FP(29), LR(30) at [SP]
        pairs_x: list[tuple[int, int]] = [(FP, LR)]
        for i in range(0, len(saved_x), 2):
            r1 = saved_x[i]
            r2 = saved_x[i + 1] if i + 1 < len(saved_x) else XZR
            pairs_x.append((r1, r2))
        pairs_d: list[tuple[int, int | None]] = []
        for i in range(0, len(saved_d), 2):
            d1 = saved_d[i]
            d2 = saved_d[i + 1] if i + 1 < len(saved_d) else None
            pairs_d.append((d1, d2))
        save_bytes = (len(pairs_x) + len(pairs_d)) * 16
        local_bytes = (frame_bytes + 15) & ~15
        total = save_bytes + local_bytes
        if total > 0:
            self.sub_imm(SP, SP, total)
        off = local_bytes
        for r1, r2 in pairs_x:
            self.stp_x(r1, r2, SP, off)
            off += 16
        for d1, d2 in pairs_d:
            if d2 is not None:
                self.stp_d(d1, d2, SP, off)
            else:
                self.str_d(d1, SP, off)
            off += 16
        self.add_imm(FP, SP, local_bytes)
        return total

    def epilogue(self, saved_x: tuple[int, ...] = (), saved_d: tuple[int, ...] = (), frame_bytes: int = 0) -> None:
        pairs_x: list[tuple[int, int]] = [(FP, LR)]
        for i in range(0, len(saved_x), 2):
            r1 = saved_x[i]
            r2 = saved_x[i + 1] if i + 1 < len(saved_x) else XZR
            pairs_x.append((r1, r2))
        pairs_d: list[tuple[int, int | None]] = []
        for i in range(0, len(saved_d), 2):
            d1 = saved_d[i]
            d2 = saved_d[i + 1] if i + 1 < len(saved_d) else None
            pairs_d.append((d1, d2))
        local_bytes = (frame_bytes + 15) & ~15
        total = (len(pairs_x) + len(pairs_d)) * 16 + local_bytes
        off = local_bytes
        for r1, r2 in pairs_x:
            self.ldp_x(r1, r2, SP, off)
            off += 16
        for d1, d2 in pairs_d:
            if d2 is not None:
                self.ldp_d(d1, d2, SP, off)
            else:
                self.ldr_d(d1, SP, off)
            off += 16
        if total > 0:
            self.add_imm(SP, SP, total)
        self.ret()

    # ---------------- Finalization ----------------

    def assemble(self) -> tuple[bytes, bytes]:
        """Resolve all branch and constant-pool fixups.

        Returns (code_bytes, rodata_bytes) where rodata immediately follows code
        at an 8-byte aligned offset.
        """
        code_len = len(self.insns) * 4
        pad = (8 - (code_len % 8)) % 8
        ro_base = code_len + pad
        ro_buf = bytearray()
        ro_labels: dict[str, int] = {}
        for lbl, payload in self.const_order:
            # Align each entry to 8 bytes
            if len(ro_buf) % 8 != 0:
                ro_buf.extend(b"\x00" * (8 - len(ro_buf) % 8))
            ro_labels[lbl] = ro_base + len(ro_buf)
            ro_buf.extend(payload)

        all_labels = dict(self.labels)
        all_labels.update(ro_labels)

        insns = list(self.insns)
        for idx, kind, lbl, extra in self.fixups:
            if lbl not in all_labels:
                raise KeyError(f"Undefined label: {lbl}")
            pc = idx * 4
            target = all_labels[lbl]
            delta = target - pc
            if kind == "b":
                assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27)
                insns[idx] = 0x14000000 | ((delta // 4) & 0x03FFFFFF)
            elif kind == "bl":
                assert delta % 4 == 0 and -(1 << 27) <= delta < (1 << 27)
                insns[idx] = 0x94000000 | ((delta // 4) & 0x03FFFFFF)
            elif kind == "b_cond":
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
                insns[idx] = 0x54000000 | (((delta // 4) & 0x7FFFF) << 5) | extra
            elif kind == "cbz":
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
                insns[idx] = 0xB4000000 | (((delta // 4) & 0x7FFFF) << 5) | extra
            elif kind == "cbnz":
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20)
                insns[idx] = 0xB5000000 | (((delta // 4) & 0x7FFFF) << 5) | extra
            elif kind == "adr":
                assert -(1 << 20) <= delta < (1 << 20), f"ADR out of range: {delta} for {lbl}"
                immlo = delta & 0x3
                immhi = (delta >> 2) & 0x7FFFF
                insns[idx] = 0x10000000 | (immlo << 29) | (immhi << 5) | extra
            elif kind == "ldr_d_lit":
                assert delta % 4 == 0 and -(1 << 20) <= delta < (1 << 20), f"LDR lit out of range: {delta}"
                insns[idx] = 0x5C000000 | (((delta // 4) & 0x7FFFF) << 5) | extra
            else:
                raise ValueError(f"Unknown fixup kind: {kind}")

        code_bytes = b"".join(struct.pack("<I", w) for w in insns)
        return code_bytes, (b"\x00" * pad) + bytes(ro_buf)
