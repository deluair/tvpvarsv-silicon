"""NEON-vectorized ARM64 linear algebra, O(T) Chan-Eisenstat band-Cholesky precision
sampler, and Omori (10-comp) / KSC (7-comp) stochastic volatility smoother.

All hot inner loops emit real 128-bit Apple Silicon NEON FP64 SIMD instructions:
ld1, st1, fmla.2d, fmls.2d, fadd.2d, fsub.2d, fmul.2d, dup.2d, faddp.
"""

from __future__ import annotations

import math

from .arm64_asm import SP, Arm64Asm
from .constants import (
    KSC7_INV_V,
    KSC7_LOG_CONST,
    KSC7_M,
    OMORI10_INV_V,
    OMORI10_LOG_CONST,
    OMORI10_M,
)


def emit_linalg_and_sv(a: Arm64Asm) -> None:
    """Emit NEON vector kernels, block-tridiagonal precision sampler, and SV smoother."""
    # Emit read-only mixture tables once into constant pool
    a.add_const_table_f64("omori_m", OMORI10_M)
    a.add_const_table_f64("omori_inv_v", OMORI10_INV_V)
    a.add_const_table_f64("omori_log_c", OMORI10_LOG_CONST)
    a.add_const_table_f64("ksc_m", KSC7_M)
    a.add_const_table_f64("ksc_inv_v", KSC7_INV_V)
    a.add_const_table_f64("ksc_log_c", KSC7_LOG_CONST)

    _emit_neon_vec_ops(a)
    _emit_neon_matrix_ops(a)
    _emit_band_precision_sampler(a)
    _emit_sv_kernels(a)


def _emit_neon_vec_ops(a: Arm64Asm) -> None:
    # neon_zero_f64(x0=ptr, x1=n)
    a.label("neon_zero_f64")
    a.zero_v(0)
    a.lsr_imm(9, 1, 1)  # n // 2
    a.cbz(9, ".nz_tail")
    a.label(".nz_loop")
    a.st1_2d_post(0, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nz_loop")
    a.label(".nz_tail")
    a.tst_bit0(1)
    a.b_cond("eq", ".nz_done")
    a.str_d(0, 0, 0)
    a.label(".nz_done")
    a.ret()

    # neon_copy_f64(x0=dst, x1=src, x2=n)
    a.label("neon_copy_f64")
    a.lsr_imm(9, 2, 1)
    a.cbz(9, ".nc_tail")
    a.label(".nc_loop")
    a.ld1_2d_post(0, 1)
    a.st1_2d_post(0, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nc_loop")
    a.label(".nc_tail")
    a.tst_bit0(2)
    a.b_cond("eq", ".nc_done")
    a.ldr_d(0, 1, 0)
    a.str_d(0, 0, 0)
    a.label(".nc_done")
    a.ret()

    # neon_dot(x0=a, x1=b, x2=n) -> d0 = sum_{i=0}^{n-1} a[i] * b[i]
    # Pure leaf using real NEON ld1 + fmla.2d + faddp!
    a.label("neon_dot")
    a.zero_v(0)
    a.lsr_imm(9, 2, 1)
    a.cbz(9, ".nd_reduce")
    a.label(".nd_loop")
    a.ld1_2d_post(1, 0)
    a.ld1_2d_post(2, 1)
    a.fmla_2d(0, 1, 2)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nd_loop")
    a.label(".nd_reduce")
    a.faddp_d(0, 0)
    a.tst_bit0(2)
    a.b_cond("eq", ".nd_done")
    a.ldr_d(1, 0, 0)
    a.ldr_d(2, 1, 0)
    a.fmadd_d(0, 1, 2, 0)
    a.label(".nd_done")
    a.ret()

    # neon_axpy_add(x0=y, x1=x, d0=alpha, x2=n): y[i] += alpha * x[i]
    a.label("neon_axpy_add")
    a.dup_2d_d0(1, 0)
    a.lsr_imm(9, 2, 1)
    a.cbz(9, ".naa_tail")
    a.label(".naa_loop")
    a.ld1_2d(2, 0)
    a.ld1_2d_post(3, 1)
    a.fmla_2d(2, 3, 1)
    a.st1_2d_post(2, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".naa_loop")
    a.label(".naa_tail")
    a.tst_bit0(2)
    a.b_cond("eq", ".naa_done")
    a.ldr_d(2, 0, 0)
    a.ldr_d(3, 1, 0)
    a.fmadd_d(2, 3, 0, 2)
    a.str_d(2, 0, 0)
    a.label(".naa_done")
    a.ret()

    # neon_axpy_sub(x0=y, x1=x, d0=alpha, x2=n): y[i] -= alpha * x[i]
    a.label("neon_axpy_sub")
    a.dup_2d_d0(1, 0)
    a.lsr_imm(9, 2, 1)
    a.cbz(9, ".nas_tail")
    a.label(".nas_loop")
    a.ld1_2d(2, 0)
    a.ld1_2d_post(3, 1)
    a.fmls_2d(2, 3, 1)
    a.st1_2d_post(2, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nas_loop")
    a.label(".nas_tail")
    a.tst_bit0(2)
    a.b_cond("eq", ".nas_done")
    a.ldr_d(2, 0, 0)
    a.ldr_d(3, 1, 0)
    a.fmsub_d(2, 3, 0, 2)
    a.str_d(2, 0, 0)
    a.label(".nas_done")
    a.ret()

    # neon_vec_add(x0=dst, x1=a, x2=b, x3=n): dst[i] = a[i] + b[i] using NEON fadd.2d
    a.label("neon_vec_add")
    a.lsr_imm(9, 3, 1)
    a.cbz(9, ".nva_tail")
    a.label(".nva_loop")
    a.ld1_2d_post(0, 1)
    a.ld1_2d_post(1, 2)
    a.fadd_2d(0, 0, 1)
    a.st1_2d_post(0, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nva_loop")
    a.label(".nva_tail")
    a.tst_bit0(3)
    a.b_cond("eq", ".nva_done")
    a.ldr_d(0, 1, 0)
    a.ldr_d(1, 2, 0)
    a.fadd_d(0, 0, 1)
    a.str_d(0, 0, 0)
    a.label(".nva_done")
    a.ret()

    # neon_scale_f64(x0=dst, x1=src, d0=alpha, x2=n): dst[i] = alpha * src[i] using NEON fmul.2d
    a.label("neon_scale_f64")
    a.dup_2d_d0(1, 0)
    a.lsr_imm(9, 2, 1)
    a.cbz(9, ".nsc_tail")
    a.label(".nsc_loop")
    a.ld1_2d_post(2, 1)
    a.fmul_2d(2, 2, 1)
    a.st1_2d_post(2, 0)
    a.sub_imm(9, 9, 1)
    a.cbnz(9, ".nsc_loop")
    a.label(".nsc_tail")
    a.tst_bit0(2)
    a.b_cond("eq", ".nsc_done")
    a.ldr_d(2, 1, 0)
    a.fmul_d(2, 2, 0)
    a.str_d(2, 0, 0)
    a.label(".nsc_done")
    a.ret()

    # neon_outer_add(x0=A_dxd, x1=x_d, d0=scale, x2=d): A += scale * x * x^T
    a.label("neon_outer_add")
    a.prologue(saved_x=(19, 20, 21, 22), saved_d=(8,))
    a.mov(19, 0)      # A
    a.mov(20, 1)      # x
    a.mov(21, 2)      # d
    a.fmov_d(8, 0)    # scale
    a.movz(22, 0, 0)  # row i = 0
    a.label(".noa_row")
    a.cmp(22, 21)
    a.b_cond("ge", ".noa_done")
    a.ldr_d_idx(0, 20, 22)
    a.fmul_d(0, 0, 8)         # alpha = scale * x[i]
    a.mul(9, 22, 21)
    a.add(0, 19, 9, lsl=3)    # row ptr A + i*d*8
    a.mov(1, 20)              # x
    a.mov(2, 21)              # d
    a.bl("neon_axpy_add")
    a.add_imm(22, 22, 1)
    a.b(".noa_row")
    a.label(".noa_done")
    a.epilogue(saved_x=(19, 20, 21, 22), saved_d=(8,))


def _emit_inline_dot(a: Arm64Asm, ptr_a: int, ptr_b: int, n_reg: int, out_d: int = 0) -> None:
    """Emit dual-accumulator 4-wide unrolled inline NEON ld1 + fmla.2d + fadd.2d + faddp dot product.
    Hides Apple M4's 4-cycle FP64 FMA latency across two independent 128-bit NEON pipelines.
    Clobbers: ptr_a, ptr_b, x13, v0..v5 (plus out_d). Zero BL overhead!
    """
    lbl_l4 = a.new_label("idot4_l")
    lbl_rem2 = a.new_label("idot2_c")
    lbl_red = a.new_label("idot_r")
    lbl_done = a.new_label("idot_d")
    a.zero_v(out_d)
    a.zero_v(5)
    a.lsr_imm(13, n_reg, 2)       # n // 4
    a.cbz(13, lbl_rem2)
    a.label(lbl_l4)
    a.ld1_2d_post(1, ptr_a)
    a.ld1_2d_post(2, ptr_b)
    a.fmla_2d(out_d, 1, 2)
    a.ld1_2d_post(3, ptr_a)
    a.ld1_2d_post(4, ptr_b)
    a.fmla_2d(5, 3, 4)
    a.sub_imm(13, 13, 1)
    a.cbnz(13, lbl_l4)
    a.fadd_2d(out_d, out_d, 5)
    a.label(lbl_rem2)
    # Check bit 1 (remaining 2 elements)
    a.lsr_imm(13, n_reg, 1)
    a.tst_bit0(13)
    a.b_cond("eq", lbl_red)
    a.ld1_2d_post(1, ptr_a)
    a.ld1_2d_post(2, ptr_b)
    a.fmla_2d(out_d, 1, 2)
    a.label(lbl_red)
    a.faddp_d(out_d, out_d)
    a.tst_bit0(n_reg)
    a.b_cond("eq", lbl_done)
    a.ldr_d(1, ptr_a, 0)
    a.ldr_d(2, ptr_b, 0)
    a.fmadd_d(out_d, 1, 2, out_d)
    a.label(lbl_done)


def _emit_inline_axpy(a: Arm64Asm, ptr_y: int, ptr_x: int, alpha_d: int, n_reg: int, subtract: bool = False) -> None:
    """Emit inline NEON dup.2d + ld1 + fmla/fmls.2d + st1.
    Clobbers: ptr_y, ptr_x, x13, v1..v3. Zero BL overhead!
    """
    lbl_loop = a.new_label("iax_l")
    lbl_tail = a.new_label("iax_t")
    lbl_done = a.new_label("iax_d")
    a.dup_2d_d0(1, alpha_d)
    a.lsr_imm(13, n_reg, 1)
    a.cbz(13, lbl_tail)
    a.label(lbl_loop)
    a.ld1_2d(2, ptr_y)
    a.ld1_2d_post(3, ptr_x)
    if subtract:
        a.fmls_2d(2, 3, 1)
    else:
        a.fmla_2d(2, 3, 1)
    a.st1_2d_post(2, ptr_y)
    a.sub_imm(13, 13, 1)
    a.cbnz(13, lbl_loop)
    a.label(lbl_tail)
    a.tst_bit0(n_reg)
    a.b_cond("eq", lbl_done)
    a.ldr_d(2, ptr_y, 0)
    a.ldr_d(3, ptr_x, 0)
    if subtract:
        a.fmsub_d(2, 3, alpha_d, 2)
    else:
        a.fmadd_d(2, 3, alpha_d, 2)
    a.str_d(2, ptr_y, 0)
    a.label(lbl_done)


def _emit_neon_matrix_ops(a: Arm64Asm) -> None:
    """Emit fully inlined leaf-level NEON d x d Cholesky, TRSM, SYRK-sub, TRSV, GEMV-sub."""

    # neon_outer_add_fast(x0=A_dxd, x1=x_d, d0=scale, x2=d): pure leaf A += scale * x * x^T
    # (Replaces call-heavy neon_outer_add!)
    a.label("neon_outer_add_fast")
    # Paired rows of the noncentred ASIS normal equations. Reuse the
    # measurement vector and fill complete 2x2 tiles along the diagonal.
    for half in _SMALL:
        a.cmp_imm(2, 2 * half)
        a.b_cond("ne", f".outer_skip_{half}")
        a.dup_2d_d0(0, 0)
        for j in range(half):
            a.ldr_q(16 + j, 1, j * 16)
        for i in range(half):
            a.fmul_2d(1, 16 + i, 0)
            a.dup_2d_d0(2, 1)
            a.dup_2d_d1(3, 1)
            for j in range(i + 1):
                off = (2 * i * half + j) * 16
                a.ldr_q(4, 0, off)
                a.ldr_q(5, 0, off + 16 * half)
                a.fmla_2d(4, 2, 16 + j)
                a.fmla_2d(5, 3, 16 + j)
                a.str_q(4, 0, off)
                a.str_q(5, 0, off + 16 * half)
        a.ret()
        a.label(f".outer_skip_{half}")
    a.mov(14, 0)           # row_ptr = A
    a.movz(15, 0, 0)       # i = 0
    a.label(".noaf_row")
    a.cmp(15, 2)
    a.b_cond("ge", ".noaf_done")
    a.ldr_d_idx(4, 1, 15)
    a.fmul_d(4, 4, 0)      # alpha = scale * x[i]
    a.mov(11, 14)          # y = row_ptr
    a.mov(12, 1)  # x = x_d
    a.add_imm(10, 15, 1)  # Only lower Cholesky storage is read
    _emit_inline_axpy(a, 11, 12, 4, 10, subtract=False)
    a.add(14, 14, 2, lsl=3)
    a.add_imm(15, 15, 1)
    a.b(".noaf_row")
    a.label(".noaf_done")
    a.ret()

    # neon_chol_d(x0=A, x1=L, x2=d) -> d0 = sum_{i=0}^{d-1} log(L[i,i])
    # Inline NEON dot products (zero inner BL calls!)
    a.label(".invalid_pivot")
    a.movz(0, 23, 0)
    a.b("sys_exit")
    a.label("neon_chol_d")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24), saved_d=(8, 9))
    a.mov(19, 0)      # A
    a.mov(20, 1)      # L
    a.mov(21, 2)      # d
    a.mul(1, 21, 21)
    a.mov(0, 20)
    a.bl("neon_zero_f64")

    a.ldr_d_lit(8, 0.0)   # d8 = sum_log_diag
    a.movz(22, 0, 0)      # i = 0
    a.label(".chol_i")
    a.cmp(22, 21)
    a.b_cond("ge", ".chol_done")
    a.mul(24, 22, 21)     # i * d
    a.add(14, 20, 24, lsl=3)    # &L[i, 0]

    # Off-diagonal j = 0 .. i-1
    a.movz(23, 0, 0)
    a.mov(15, 20)               # &L[j, 0] (starts at j=0)
    a.label(".chol_j")
    a.cmp(23, 22)
    a.b_cond("ge", ".chol_diag")
    a.mov(11, 14)               # &L[i, 0]
    a.mov(12, 15)               # &L[j, 0]
    _emit_inline_dot(a, 11, 12, 23, out_d=0)
    a.add(9, 24, 23)            # i*d + j
    a.ldr_d_idx(1, 19, 9)       # A[i, j]
    a.fsub_d(1, 1, 0)
    a.ldr_d_idx(2, 15, 23)      # L[j, j] = (&L[j,0])[j]
    a.fdiv_d(1, 1, 2)
    a.str_d_idx(1, 14, 23)      # L[i, j]
    a.add(15, 15, 21, lsl=3)    # advance &L[j,0] by d*8
    a.add_imm(23, 23, 1)
    a.b(".chol_j")

    a.label(".chol_diag")
    a.mov(11, 14)
    a.mov(12, 14)
    _emit_inline_dot(a, 11, 12, 22, out_d=0)
    a.add(9, 24, 22)            # i*d + i
    a.ldr_d_idx(1, 19, 9)       # A[i, i]
    a.fsub_d(1, 1, 0)
    a.fcmp_d_zero(1)
    a.b_cond("le", ".invalid_pivot")
    a.fsqrt_d(9, 1)             # d9 = L[i, i]
    a.str_d_idx(9, 14, 22)
    a.fmov_d(0, 9)
    a.bl("fn_log")
    a.fadd_d(8, 8, 0)

    a.add_imm(22, 22, 1)
    a.b(".chol_i")

    a.label(".chol_done")
    a.fmov_d(0, 8)
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24), saved_d=(8, 9))

    # neon_trsm_right(x0=E, x1=Lprev, x2=Lsub, x3=d): pure leaf! Zero stack frame, inline NEON dot!
    a.label("neon_trsm_right")
    a.mov(4, 2)       # Lsub_row = Lsub
    a.mov(5, 0)       # E_row = E
    a.movz(6, 0, 0)   # i = 0
    a.label(".trsm_i")
    a.cmp(6, 3)
    a.b_cond("ge", ".trsm_done")
    a.movz(7, 0, 0)   # j = 0
    a.mov(14, 1)      # Lprev_row = Lprev
    a.label(".trsm_j")
    a.cmp(7, 3)
    a.b_cond("ge", ".trsm_i_next")
    a.mov(11, 4)      # &Lsub[i, 0]
    a.mov(12, 14)     # &Lprev[j, 0]
    _emit_inline_dot(a, 11, 12, 7, out_d=0)
    a.ldr_d_idx(1, 5, 7)       # E[i, j]
    a.fsub_d(1, 1, 0)
    a.ldr_d_idx(2, 14, 7)      # Lprev[j, j]
    a.fdiv_d(1, 1, 2)
    a.str_d_idx(1, 4, 7)       # Lsub[i, j]
    a.add(14, 14, 3, lsl=3)
    a.add_imm(7, 7, 1)
    a.b(".trsm_j")
    a.label(".trsm_i_next")
    a.add(4, 4, 3, lsl=3)
    a.add(5, 5, 3, lsl=3)
    a.add_imm(6, 6, 1)
    a.b(".trsm_i")
    a.label(".trsm_done")
    a.ret()

    # neon_syrk_sub(x0=C_out, x1=D_in, x2=Lsub, x3=d): pure leaf! Zero stack frame, inline NEON dot!
    a.label("neon_syrk_sub")
    a.mov(4, 2)       # Lsub_i = Lsub
    a.mov(5, 1)       # D_i = D_in
    a.mov(6, 0)       # C_i = C_out
    a.movz(7, 0, 0)   # i = 0
    a.label(".syrk_i")
    a.cmp(7, 3)
    a.b_cond("ge", ".syrk_done")
    a.movz(9, 0, 0)   # j = 0 .. i
    a.mov(14, 2)      # Lsub_j = Lsub
    a.mov(15, 0)      # C_j = C_out
    a.label(".syrk_j")
    a.cmp(9, 7)
    a.b_cond("gt", ".syrk_i_next")
    a.mov(11, 4)
    a.mov(12, 14)
    _emit_inline_dot(a, 11, 12, 3, out_d=0)
    a.ldr_d_idx(1, 5, 9)       # D[i, j]
    a.fsub_d(1, 1, 0)
    a.str_d_idx(1, 6, 9)       # C[i, j]
    a.str_d_idx(1, 15, 7)      # C[j, i]
    a.add(14, 14, 3, lsl=3)
    a.add(15, 15, 3, lsl=3)
    a.add_imm(9, 9, 1)
    a.b(".syrk_j")
    a.label(".syrk_i_next")
    a.add(4, 4, 3, lsl=3)
    a.add(5, 5, 3, lsl=3)
    a.add(6, 6, 3, lsl=3)
    a.add_imm(7, 7, 1)
    a.b(".syrk_i")
    a.label(".syrk_done")
    a.ret()

    # neon_trsv_lower(x0=L, x1=b, x2=y, x3=d): pure leaf! Inline NEON dot!
    a.label("neon_trsv_lower")
    a.mov(4, 0)       # L_row = L
    a.movz(5, 0, 0)   # i = 0
    a.label(".trsvl_i")
    a.cmp(5, 3)
    a.b_cond("ge", ".trsvl_done")
    a.mov(11, 4)      # &L[i, 0]
    a.mov(12, 2)      # &y[0]
    _emit_inline_dot(a, 11, 12, 5, out_d=0)
    a.ldr_d_idx(1, 1, 5)       # b[i]
    a.fsub_d(1, 1, 0)
    a.ldr_d_idx(2, 4, 5)       # L[i, i]
    a.fdiv_d(1, 1, 2)
    a.str_d_idx(1, 2, 5)
    a.add(4, 4, 3, lsl=3)
    a.add_imm(5, 5, 1)
    a.b(".trsvl_i")
    a.label(".trsvl_done")
    a.ret()

    # neon_trsv_upper_t(x0=L, x1=w, x2=x, x3=d): pure leaf! Inline NEON fmls.2d!
    a.label("neon_trsv_upper_t")
    # If x != w, copy w -> x inline
    a.cmp(2, 1)
    a.b_cond("eq", ".trsvu_copied")
    a.mov(11, 2)
    a.mov(12, 1)
    a.lsr_imm(13, 3, 1)
    a.cbz(13, ".trsvu_ctail")
    a.label(".trsvu_cloop")
    a.ld1_2d_post(0, 12)
    a.st1_2d_post(0, 11)
    a.sub_imm(13, 13, 1)
    a.cbnz(13, ".trsvu_cloop")
    a.label(".trsvu_ctail")
    a.tst_bit0(3)
    a.b_cond("eq", ".trsvu_copied")
    a.ldr_d(0, 12, 0)
    a.str_d(0, 11, 0)

    a.label(".trsvu_copied")
    a.mov(5, 3)            # i = d
    a.mul(6, 3, 3)
    a.add(4, 0, 6, lsl=3)  # L_row = L + d*d*8
    a.label(".trsvu_loop")
    a.cbz(5, ".trsvu_done")
    a.sub_imm(5, 5, 1)
    a.sub(4, 4, 3, lsl=3)  # L_row = &L[i, 0]
    a.ldr_d_idx(0, 2, 5)   # x[i]
    a.ldr_d_idx(1, 4, 5)   # L[i, i]
    a.fdiv_d(0, 0, 1)
    a.str_d_idx(0, 2, 5)   # x[i] /= L[i, i]
    a.cbz(5, ".trsvu_done")
    a.mov(11, 2)           # &x[0]
    a.mov(12, 4)           # &L[i, 0]
    _emit_inline_axpy(a, 11, 12, 0, 5, subtract=True)
    a.b(".trsvu_loop")
    a.label(".trsvu_done")
    a.ret()

    # neon_gemv_sub(x0=y, x1=A, x2=x, x3=d): pure leaf! Inline NEON dot!
    a.label("neon_gemv_sub")
    a.mov(4, 1)       # A_row = A
    a.movz(5, 0, 0)   # i = 0
    a.label(".gvs_loop")
    a.cmp(5, 3)
    a.b_cond("ge", ".gvs_done")
    a.mov(11, 4)
    a.mov(12, 2)
    _emit_inline_dot(a, 11, 12, 3, out_d=0)
    a.ldr_d_idx(1, 0, 5)
    a.fsub_d(1, 1, 0)
    a.str_d_idx(1, 0, 5)
    a.add(4, 4, 3, lsl=3)
    a.add_imm(5, 5, 1)
    a.b(".gvs_loop")
    a.label(".gvs_done")
    a.ret()

    # neon_gemv_t_sub(x0=y, x1=A, x2=x, x3=d): pure leaf! Inline NEON fmls.2d!
    a.label("neon_gemv_t_sub")
    a.mov(4, 1)       # A_row = A
    a.movz(5, 0, 0)   # i = 0
    a.label(".gvts_loop")
    a.cmp(5, 3)
    a.b_cond("ge", ".gvts_done")
    a.ldr_d_idx(0, 2, 5)   # x[i]
    a.mov(11, 0)           # &y[0]
    a.mov(12, 4)           # &A[i, 0]
    _emit_inline_axpy(a, 11, 12, 0, 3, subtract=True)
    a.add(4, 4, 3, lsl=3)
    a.add_imm(5, 5, 1)
    a.b(".gvts_loop")
    a.label(".gvts_done")
    a.ret()


# Dimensions of the three triangular equations in a trivariate VAR(1).
_SMALL = (4, 5, 6)


def _emit_rw_factor(a: Arm64Asm, d: int) -> None:
    """Unroll the diagonal-innovation factor. The subblock fits in 21 FP registers."""
    a.label(f"rw_factor_{d}")
    block = 8 * d * d
    regs = iter([*range(3, 8), *range(16, 32)])
    upper = {(i, j): next(regs) for i in range(d) for j in range(i, d)}

    def offset(i, j):
        return 8 * (i * d + j)

    # x0 D, x1 E, x2 Ldiag, x3 Lsub, x4 T. Initially no preceding block.
    a.zero_v(0)
    for reg in upper.values():
        a.zero_v(reg)
    a.b(f".rw_chol_{d}")
    a.label(f".rw_next_{d}")
    for j in range(d):
        a.ldr_d(2, 2, offset(j, j))
        for i in range(j + 1):
            reg = upper[i, j]
            if i == j:
                a.ldr_d(reg, 1, offset(i, j))
            else:
                a.zero_v(reg)
                for k in range(i, j):
                    a.ldr_d(1, 2, offset(j, k))
                    a.fmsub_d(reg, 1, upper[i, k], reg)
            a.fdiv_d(reg, reg, 2)
            a.str_d(reg, 3, offset(i, j))
        for i in range(j + 1, d):
            a.str_d(0, 3, offset(i, j))
    a.add_imm(1, 1, block)
    a.add_imm(2, 2, block)
    a.add_imm(3, 3, block)
    a.label(f".rw_chol_{d}")
    # Fuse the Schur complement with the lower Cholesky. Preserve separate
    # dot products to avoid cancellation in tightly shrunk innovations.
    for j in range(d):
        for i in range(j, d):
            a.zero_v(0)
            for k in range(i, d):
                a.fmadd_d(0, upper[i, k], upper[j, k], 0)
            a.ldr_d(1, 0, offset(i, j))
            a.fsub_d(0, 1, 0)
            if j:
                # The current (j,i) subblock entry is now dead.
                tmp = upper[j, i]
                a.zero_v(tmp)
                for k in range(j):
                    a.ldr_d(1, 2, offset(i, k))
                    a.ldr_d(2, 2, offset(j, k))
                    a.fmadd_d(tmp, 1, 2, tmp)
                a.fsub_d(0, 0, tmp)
            if i == j:
                a.fcmp_d_zero(0)
                a.b_cond("le", ".invalid_pivot")
                a.fsqrt_d(0, 0)
            else:
                a.ldr_d(1, 2, offset(j, j))
                a.fdiv_d(0, 0, 1)
            a.str_d(0, 2, offset(i, j))
    a.zero_v(0)
    a.add_imm(0, 0, block)
    a.sub_imm(4, 4, 1)
    a.cbnz(4, f".rw_next_{d}")
    a.ret()


def _emit_small_solve(a: Arm64Asm, d: int, reverse: bool) -> None:
    """Solve with dense subblocks. Keep both adjacent state vectors in registers."""
    label = f".solve_{d}_{int(reverse)}"
    a.cmp_imm(5, d)
    a.b_cond("ne", label + "_skip")
    block = d * d * 8
    if reverse:
        a.sub_imm(6, 4, 1)
        a.movz(7, block, 0)
        a.madd(0, 6, 7, 0)
        a.madd(1, 6, 7, 1)
        a.movz(7, 8 * d, 0)
        a.madd(2, 6, 7, 2)
        a.madd(3, 6, 7, 3)
    for i in range(d):
        a.ldr_d(16 + i, 2, i * 8)
    a.b(label + "_tri")
    a.label(label)
    if reverse:
        a.sub_imm(1, 1, block)
    for i in range(d):
        a.ldr_d(22 + i, 2, i * 8)
    for i in range(d):
        for j in range(d):
            a.ldr_d(0, 1, (i * d + j) * 8)
            dst, src = (j, i) if reverse else (i, j)
            a.fmsub_d(22 + dst, 0, 16 + src, 22 + dst)
    for i in range(d):
        a.fmov_d(16 + i, 22 + i)
    if not reverse:
        a.add_imm(1, 1, block)
    a.label(label + "_tri")
    for i in reversed(range(d)) if reverse else range(d):
        a.ldr_d(0, 0, (i * d + i) * 8)
        a.fdiv_d(16 + i, 16 + i, 0)
        a.str_d(16 + i, 3, i * 8)
        for j in range(i) if reverse else range(i + 1, d):
            a.ldr_d(1, 0, (i * d + j if reverse else j * d + i) * 8)
            a.fmsub_d(16 + j, 1, 16 + i, 16 + j)
    move = a.sub_imm if reverse else a.add_imm
    move(0, 0, block)
    move(2, 2, 8 * d)
    move(3, 3, 8 * d)
    a.sub_imm(4, 4, 1)
    a.cbnz(4, label)
    a.ret()
    a.label(label + "_skip")


def _emit_band_precision_sampler(a: Arm64Asm) -> None:
    """O(T d^3) Chan-Jeliazkov (2009) / Chan-Eisenstat (2018) block-tridiagonal precision sampler."""

    # band_precision_factor(x0=D, x1=E, x2=Ldiag, x3=Lsub, x4=T, x5=d, x6=tmp_dd) -> d0=log_det_K
    for d in _SMALL:
        _emit_rw_factor(a, d)
    a.label("rw_factor")
    for d in _SMALL:
        a.cmp_imm(5, d)
        a.b_cond("eq", f"rw_factor_{d}")
    a.label("band_precision_factor")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8,))
    a.mov(19, 0)    # D
    a.mov(20, 1)    # E
    a.mov(21, 2)    # Ldiag
    a.mov(22, 3)    # Lsub
    a.mov(23, 4)    # T
    a.mov(24, 5)    # d
    a.mov(25, 6)    # tmp_dd
    a.mul(26, 24, 24)
    a.lsl_imm(26, 26, 3)  # block_bytes = d*d*8

    # t = 0: Ldiag[0] = chol(D[0])
    a.mov(0, 19)
    a.mov(1, 21)
    a.mov(2, 24)
    a.bl("neon_chol_d")
    a.fmov_d(8, 0)        # d8 = sum_log_diag

    # t = 1 .. T-1
    a.movz(27, 1, 0)
    a.label(".bpf_loop")
    a.cmp(27, 23)
    a.b_cond("ge", ".bpf_done")

    # 1. Lsub[t-1] * Ldiag[t-1]^T = E[t-1]
    a.sub_imm(9, 27, 1)
    a.mul(10, 9, 26)      # (t-1) * block_bytes
    a.add(0, 20, 10)      # &E[t-1]
    a.add(1, 21, 10)      # &Ldiag[t-1]
    a.add(2, 22, 10)      # &Lsub[t-1]
    a.mov(3, 24)
    a.bl("neon_trsm_right")

    # 2. tmp = D[t] - Lsub[t-1] * Lsub[t-1]^T
    a.mul(11, 27, 26)     # t * block_bytes
    a.sub_imm(9, 27, 1)
    a.mul(10, 9, 26)      # (t-1) * block_bytes
    a.mov(0, 25)          # tmp
    a.add(1, 19, 11)      # &D[t]
    a.add(2, 22, 10)      # &Lsub[t-1]
    a.mov(3, 24)
    a.bl("neon_syrk_sub")

    # 3. Ldiag[t] = chol(tmp)
    a.mul(11, 27, 26)
    a.mov(0, 25)
    a.add(1, 21, 11)      # &Ldiag[t]
    a.mov(2, 24)
    a.bl("neon_chol_d")
    a.fadd_d(8, 8, 0)

    a.add_imm(27, 27, 1)
    a.b(".bpf_loop")

    a.label(".bpf_done")
    a.fadd_d(0, 8, 8)     # log|K| = 2 * sum_log_diag
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8,))

    # band_forward_solve(x0=Ldiag, x1=Lsub, x2=b, x3=v, x4=T, x5=d)
    # Solves L * v = b
    a.label("band_forward_solve")
    for d in _SMALL:
        _emit_small_solve(a, d, reverse=False)
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))
    a.mov(19, 0)   # Ldiag
    a.mov(20, 1)   # Lsub
    a.mov(21, 2)   # b
    a.mov(22, 3)   # v
    a.mov(23, 4)   # T
    a.mov(24, 5)   # d
    a.mul(25, 24, 24)
    a.lsl_imm(25, 25, 3)   # block_bytes
    a.lsl_imm(26, 24, 3)   # vec_bytes = d*8

    # t = 0: Ldiag[0] * v[0] = b[0]
    a.mov(0, 19)
    a.mov(1, 21)
    a.mov(2, 22)
    a.mov(3, 24)
    a.bl("neon_trsv_lower")

    # t = 1 .. T-1:
    #   v[t] = b[t] - Lsub[t-1] * v[t-1]
    #   Ldiag[t] * v[t] = v[t]
    a.movz(27, 1, 0)
    a.label(".bfs_loop")
    a.cmp(27, 23)
    a.b_cond("ge", ".bfs_done")

    a.mul(9, 27, 26)       # t * vec_bytes
    a.add(0, 22, 9)        # &v[t]
    a.add(1, 21, 9)        # &b[t]
    a.mov(2, 24)
    a.bl("neon_copy_f64")

    a.mul(9, 27, 26)       # t * vec_bytes
    a.sub_imm(10, 27, 1)
    a.mul(11, 10, 25)      # (t-1) * block_bytes
    a.mul(12, 10, 26)      # (t-1) * vec_bytes
    a.add(0, 22, 9)        # &v[t]
    a.add(1, 20, 11)       # &Lsub[t-1]
    a.add(2, 22, 12)       # &v[t-1]
    a.mov(3, 24)
    a.bl("neon_gemv_sub")

    a.mul(9, 27, 26)
    a.mul(11, 27, 25)
    a.add(0, 19, 11)       # &Ldiag[t]
    a.add(1, 22, 9)        # &v[t]
    a.add(2, 22, 9)        # &v[t] (in-place)
    a.mov(3, 24)
    a.bl("neon_trsv_lower")

    a.add_imm(27, 27, 1)
    a.b(".bfs_loop")
    a.label(".bfs_done")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))

    # band_backward_solve(x0=Ldiag, x1=Lsub, x2=w, x3=x_out, x4=T, x5=d)
    # Solves L^T * x_out = w  (safe if x_out == w)
    a.label("band_backward_solve")
    for d in _SMALL:
        _emit_small_solve(a, d, reverse=True)
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))
    a.mov(19, 0)   # Ldiag
    a.mov(20, 1)   # Lsub
    a.mov(21, 2)   # w
    a.mov(22, 3)   # x_out
    a.mov(23, 4)   # T
    a.mov(24, 5)   # d
    a.mul(25, 24, 24)
    a.lsl_imm(25, 25, 3)   # block_bytes
    a.lsl_imm(26, 24, 3)   # vec_bytes

    # t = T-1: Ldiag[T-1]^T * x[T-1] = w[T-1]
    a.sub_imm(27, 23, 1)
    a.mul(9, 27, 25)
    a.mul(10, 27, 26)
    a.add(0, 19, 9)
    a.add(1, 21, 10)
    a.add(2, 22, 10)
    a.mov(3, 24)
    a.bl("neon_trsv_upper_t")

    # t = T-2 down to 0
    a.label(".bbs_loop")
    a.cbz(27, ".bbs_done")
    a.sub_imm(27, 27, 1)

    # Copy w[t] -> x[t] if x_out != w
    a.cmp(22, 21)
    a.b_cond("eq", ".bbs_sub")
    a.mul(10, 27, 26)
    a.add(0, 22, 10)
    a.add(1, 21, 10)
    a.mov(2, 24)
    a.bl("neon_copy_f64")

    a.label(".bbs_sub")
    # x[t] -= Lsub[t]^T * x[t+1]
    a.mul(10, 27, 26)      # t * vec_bytes
    a.mul(9, 27, 25)       # t * block_bytes
    a.add(11, 10, 26)      # (t+1) * vec_bytes
    a.add(0, 22, 10)       # &x[t]
    a.add(1, 20, 9)        # &Lsub[t]
    a.add(2, 22, 11)       # &x[t+1]
    a.mov(3, 24)
    a.bl("neon_gemv_t_sub")

    # Ldiag[t]^T * x[t] = x[t]
    a.mul(9, 27, 25)
    a.mul(10, 27, 26)
    a.add(0, 19, 9)
    a.add(1, 22, 10)
    a.add(2, 22, 10)
    a.mov(3, 24)
    a.bl("neon_trsv_upper_t")

    a.b(".bbs_loop")
    a.label(".bbs_done")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))


def _emit_omori_indicator(a: Arm64Asm) -> None:
    """Sample one indicator in registers. Five independent FP64 pairs share constants."""

    def broadcast(reg, x):
        a.ldr_d_lit(reg, x)
        a.dup_2d_d0(reg, reg)

    pairs = range(5)
    a.dup_2d_d0(10, 10)
    broadcast(6, -0.5)
    for i in pairs:
        a.ldr_q(5, 26, 16 * i)
        a.fsub_2d(5, 10, 5)
        a.fmul_2d(5, 5, 5)
        a.ldr_q(7, 27, 16 * i)
        a.fmul_2d(5, 5, 7)
        a.ldr_q(i, 12, 16 * i)
        a.fmla_2d(i, 5, 6)
    a.fmax_2d(5, 0, 1)
    a.fmax_2d(6, 2, 3)
    a.fmax_2d(5, 5, 4)
    a.fmax_2d(5, 5, 6)
    a.fmaxp_d(5, 5)
    a.dup_2d_d0(5, 5)

    # exp(x) = 2^k exp(r). Adding 1.5*2^52 rounds to integral k and
    # leaves its low bits ready for a binary64 exponent adjustment.
    broadcast(6, -708.0)
    broadcast(7, 1.0 / math.log(2))
    broadcast(9, 1.5 * 2**52)
    broadcast(10, 6.93147180369123816490e-01)
    broadcast(11, 1.90821492927058770002e-10)
    for i in pairs:
        a.fsub_2d(i, i, 5)
        a.fmax_2d(i, i, 6)
        a.dup_2d_d0(16 + i, 9)
        a.fmla_2d(16 + i, i, 7)
        a.fsub_2d(21 + i, 16 + i, 9)
        a.shl_2d(16 + i, 16 + i, 52)
        a.fmls_2d(i, 21 + i, 10)
        a.fmls_2d(i, 21 + i, 11)

    src, dst = 21, 26
    for degree in range(12, -1, -1):
        a.ldr_d_lit(5, 1.0 / math.factorial(degree))
        for i in pairs:
            a.dup_2d_d0(dst + i, 5)
            if degree < 12:
                a.fmla_2d(dst + i, src + i, i)
        src, dst = dst, src
    for i in pairs:
        a.add_2d(i, src + i, 16 + i)
    for i in pairs:
        a.dup_2d_d1(17 + 2 * i, i)
    a.fmov_d(16, 0)
    for i in range(1, 10):
        a.fadd_d(16 + i, 15 + i, 16 + i if i % 2 else i // 2)
    a.fmov_d(5, 16)
    a.mov(0, 22)
    a.bl("rng_uniform")  # uniform conversion uses d16, preserve first cutoff in d5
    a.fmul_d(0, 0, 25)
    for i in range(9):
        a.movz(10, i, 0)
        a.fcmp_d(0, 5 if i == 0 else 16 + i)
        a.b_cond("le", ".sv_k_chosen")
    a.movz(10, 9, 0)
    a.b(".sv_k_chosen")


def _emit_sv_kernels(a: Arm64Asm) -> None:
    """Emit band_draw_from_v, O(T) scalar tridiagonal precision sampler, and Omori10/KSC7 SV Gibbs step."""
    a.label("band_draw_from_v")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))
    a.mov(19, 0)   # Ldiag
    a.mov(20, 1)   # Lsub
    a.mov(21, 2)   # v
    a.mov(22, 3)   # x_out
    a.mov(23, 4)   # T
    a.mov(24, 5)   # d
    a.mov(25, 6)   # rng_ptr
    a.mul(26, 23, 24)  # N = T * d
    a.mov(0, 25)
    a.mov(1, 21)
    a.mov(2, 22)
    a.mov(3, 26)
    a.bl("rng_perturb")

    # Backward solve L^T * x_out = x_out
    a.mov(0, 19)
    a.mov(1, 20)
    a.mov(2, 22)
    a.mov(3, 22)
    a.mov(4, 23)
    a.mov(5, 24)
    a.bl("band_backward_solve")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))

    # sv_tridiag_sample(x0=D, x1=E, x2=b, x3=h_out, x4=T, x5=rng_ptr, x6=scratch_3T)
    # O(T) scalar tridiagonal band-Cholesky precision sampler!
    # scratch_3T holds: l_diag[T], l_sub[T], v[T] (3 * T * 8 bytes)
    a.label("sv_tridiag_sample")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))
    a.mov(19, 0)   # D
    a.mov(20, 1)   # E (length T-1)
    a.mov(21, 2)   # b
    a.mov(22, 3)   # h_out
    a.mov(23, 4)   # T
    a.mov(24, 5)   # rng_ptr
    a.mov(25, 6)   # l_diag
    a.add(26, 25, 23, lsl=3)  # l_sub
    a.add(27, 26, 23, lsl=3)  # v

    # Forward Cholesky + forward solve in one tight O(T) pass!
    # t = 0: l_diag[0] = sqrt(D[0]), v[0] = b[0] / l_diag[0]
    a.ldr_d(0, 19, 0)
    a.ldr_d_lit(1, 1e-12)
    a.fmax_d(0, 0, 1)
    a.fsqrt_d(0, 0)
    a.str_d(0, 25, 0)
    a.ldr_d(2, 21, 0)
    a.fdiv_d(2, 2, 0)
    a.str_d(2, 27, 0)
    a.fmov_d(1, 0)
    a.fmov_d(4, 2)

    a.movz(9, 1, 0)
    a.label(".svtri_fwd")
    a.cmp(9, 23)
    a.b_cond("ge", ".svtri_z")
    a.sub_imm(10, 9, 1)
    # e = E[t-1] / l_diag[t-1]
    a.ldr_d_idx(0, 20, 10)    # E[t-1]
    a.fdiv_d(0, 0, 1)
    a.str_d_idx(0, 26, 10)    # l_sub[t-1]
    # l_diag[t] = sqrt(max(D[t] - e^2, 1e-12))
    a.ldr_d_idx(2, 19, 9)     # D[t]
    a.fmsub_d(2, 0, 0, 2)     # D[t] - e^2
    a.ldr_d_lit(3, 1e-12)
    a.fmax_d(2, 2, 3)
    a.fsqrt_d(2, 2)
    a.str_d_idx(2, 25, 9)
    # v[t] = (b[t] - e * v[t-1]) / l_diag[t]
    a.ldr_d_idx(3, 21, 9)     # b[t]
    a.fmsub_d(3, 0, 4, 3)
    a.fdiv_d(3, 3, 2)
    a.str_d_idx(3, 27, 9)
    a.fmov_d(1, 2)
    a.fmov_d(4, 3)
    a.add_imm(9, 9, 1)
    a.b(".svtri_fwd")

    a.label(".svtri_z")
    a.mov(0, 24)
    a.mov(1, 27)
    a.mov(2, 22)
    a.mov(3, 23)
    a.bl("rng_perturb")

    # Backward solve L^T * h = w
    # t = T-1: h[T-1] = w[T-1] / l_diag[T-1]
    a.sub_imm(9, 23, 1)
    a.ldr_d_idx(0, 22, 9)
    a.ldr_d_idx(1, 25, 9)
    a.fdiv_d(0, 0, 1)
    a.str_d_idx(0, 22, 9)

    a.label(".svtri_bwd")
    a.cbz(9, ".svtri_done")
    a.sub_imm(10, 9, 1)       # t = prev - 1
    # h[t] = (w[t] - l_sub[t] * h[t+1]) / l_diag[t]
    a.ldr_d_idx(1, 22, 10)    # w[t]
    a.ldr_d_idx(2, 26, 10)    # l_sub[t]
    a.fmsub_d(1, 2, 0, 1)     # d0 still holds h[t+1]!
    a.ldr_d_idx(3, 25, 10)    # l_diag[t]
    a.fdiv_d(0, 1, 3)
    a.str_d_idx(0, 22, 10)
    a.mov(9, 10)
    a.b(".svtri_bwd")

    a.label(".svtri_done")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27))

    # sv_omori_step(x0=u_ptr, x1=h_ptr, x2=T, x3=mix_type, x4=rng_ptr, x5=state_ptr, x6=scratch_6T)
    # Performs ONE exact Del Negro-Primiceri (2015) SV Gibbs sweep:
    #   1. Compute y*_t = log(u_t^2 + offset)
    #   2. Sample mixture indicator s_t | y*_t, h_t (10-comp Omori or 7-comp KSC)
    #   3. Sample h_{1:T} | y*, s, h_0, sigma2_eta via O(T) tridiagonal precision sampler
    #   4. Sample h_0 | h_1, sigma2_eta, mu_h0, V_h0
    #   5. Sample sigma2_eta | h_{0:T}, a_eta, b_eta
    #
    # state_ptr layout (56 bytes, f64):
    #   [0]  h0          (in/out)
    #   [8]  sigma2_eta  (in/out)
    #   [16] mu_h0       (in)
    #   [24] V_h0        (in)
    #   [32] a_eta       (in)
    #   [40] b_eta       (in)
    #   [48] offset      (in)
    #
    # scratch_6T layout (6 * T * 8 bytes):
    #   D[T], E[T], b[T], tri_scratch[3*T]
    FRAME_SV = 128  # local array logw[10] (80 bytes) + padding
    a.label("sv_omori_step")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9, 10, 11, 12, 13), frame_bytes=FRAME_SV)
    a.mov(19, 0)   # u_ptr
    a.mov(20, 1)   # h_ptr
    a.mov(21, 2)   # T
    a.mov(22, 4)   # rng_ptr
    a.mov(23, 5)   # state_ptr
    a.mov(24, 6)   # D = scratch[0..T]

    # Choose mixture table: mix_type == 0 -> Omori10 (K=10), else KSC7 (K=7)
    a.cbnz(3, ".sv_use_ksc")
    a.movz(25, 10, 0)          # K = 10
    a.adr(26, ".tbl_omori_m")
    a.adr(27, ".tbl_omori_inv_v")
    a.adr(9, ".tbl_omori_log_c")
    a.b(".sv_mix_ready")

    a.label(".sv_use_ksc")
    a.movz(25, 7, 0)           # K = 7
    a.adr(26, ".tbl_ksc_m")
    a.adr(27, ".tbl_ksc_inv_v")
    a.adr(9, ".tbl_ksc_log_c")

    a.label(".sv_mix_ready")
    # Save log_c ptr at [SP+96], E ptr at [SP+104], b ptr at [SP+112]
    a.str_x(9, SP, 96)
    a.add(10, 24, 21, lsl=3)   # E = scratch + T*8
    a.add(11, 10, 21, lsl=3)   # b = scratch + 2*T*8
    a.str_x(10, SP, 104)
    a.str_x(11, SP, 112)

    # Preload inv_s2 = 1 / sigma2_eta into d12, neg_inv_s2 into d13
    a.ldr_d(0, 23, 8)          # sigma2_eta
    a.ldr_d_lit(1, 1e-8)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(12, 1, 0)         # d12 = inv_s2
    a.fneg_d(13, 12)           # d13 = -inv_s2

    # Loop t = 0 .. T-1: compute y*_t, sample s_t, build D[t], E[t], b[t]
    a.movz(9, 0, 0)
    a.str_x(9, SP, 88)         # t counter at [SP+88]
    a.label(".sv_t_loop")
    a.ldr_x(9, SP, 88)
    a.cmp(9, 21)
    a.b_cond("ge", ".sv_draw_h")

    # x7 selects cached log squares for fixed-residual smoothing.
    a.ldr_d_idx(0, 19, 9)
    a.cbnz(7, ".sv_cached")
    a.fmul_d(0, 0, 0)
    a.ldr_d(1, 23, 48)         # offset
    a.fadd_d(0, 0, 1)
    a.bl("fn_log")
    a.label(".sv_cached")
    a.fmov_d(8, 0)             # d8 = y*_t
    a.ldr_x(9, SP, 88)
    a.ldr_d_idx(9, 20, 9)      # d9 = h[t]
    a.fsub_d(10, 8, 9)         # d10 = y*_t - h[t]

    # Evaluate log weights for k = 0..K-1, track max in d11
    a.ldr_x(12, SP, 96)  # log_c_ptr
    a.cmp_imm(25, 10)
    a.b_cond("ne", ".sv_ksc_scalar")
    _emit_omori_indicator(a)
    a.label(".sv_ksc_scalar")
    a.ldr_d_lit(11, -1e300)    # max_lw
    a.movz(10, 0, 0)           # k = 0
    a.label(".sv_k_lw")
    a.cmp(10, 25)
    a.b_cond("ge", ".sv_k_exp")
    a.ldr_d_idx(0, 26, 10)     # m_k
    a.fsub_d(0, 10, 0)         # diff = (y*_t - h[t]) - m_k
    a.fmul_d(0, 0, 0)          # diff^2
    a.ldr_d_idx(1, 27, 10)     # inv_v_k
    a.fmul_d(0, 0, 1)
    a.ldr_d_lit(2, -0.5)
    a.ldr_d_idx(3, 12, 10)     # log_c_k
    a.fmadd_d(0, 0, 2, 3)      # lw_k
    a.str_d_idx(0, SP, 10)     # store logw[k] at SP + k*8
    a.fmax_d(11, 11, 0)
    a.add_imm(10, 10, 1)
    a.b(".sv_k_lw")

    # Exponentiate shifted log weights and accumulate sum in d9
    a.label(".sv_k_exp")
    a.ldr_d_lit(9, 0.0)        # sum_w
    a.movz(13, 0, 0)
    a.label(".sv_k_exp_loop")
    a.cmp(13, 25)
    a.b_cond("ge", ".sv_k_sample")
    a.ldr_d_idx(0, SP, 13)
    a.fsub_d(0, 0, 11)
    a.bl("fn_exp")
    a.fadd_d(9, 9, 0)
    a.str_d_idx(9, SP, 13)  # store cumulative weight CDF[k] in SP[k]!
    a.add_imm(13, 13, 1)
    a.b(".sv_k_exp_loop")

    # Sample s_t from CDF
    a.label(".sv_k_sample")
    a.mov(0, 22)
    a.bl("rng_uniform")
    a.fmul_d(0, 0, 9)          # target = U * sum_w
    a.movz(10, 0, 0)
    a.sub_imm(11, 25, 1)       # K - 1
    a.label(".sv_k_find")
    a.cmp(10, 11)
    a.b_cond("ge", ".sv_k_chosen")
    a.ldr_d_idx(1, SP, 10)
    a.fcmp_d(0, 1)
    a.b_cond("le", ".sv_k_chosen")
    a.add_imm(10, 10, 1)
    a.b(".sv_k_find")

    a.label(".sv_k_chosen")
    # x10 = chosen component s_t!
    a.ldr_x(9, SP, 88)         # t
    a.ldr_d_idx(0, 26, 10)     # m_{s_t}
    a.ldr_d_idx(1, 27, 10)     # inv_v_{s_t}

    # Build D[t] = prior_diag + inv_v_{s_t}
    # For t < T-1: prior_diag = 2 * inv_s2 (for T > 1); for t == T-1: prior_diag = inv_s2
    a.sub_imm(11, 21, 1)       # T - 1
    a.cmp(9, 11)
    a.b_cond("eq", ".sv_last_t")
    a.fadd_d(2, 12, 12)        # 2 * inv_s2
    # Store E[t] = -inv_s2
    a.ldr_x(12, SP, 104)
    a.str_d_idx(13, 12, 9)
    a.b(".sv_store_Db")

    a.label(".sv_last_t")
    a.fmov_d(2, 12)            # inv_s2

    a.label(".sv_store_Db")
    a.fadd_d(2, 2, 1)          # D[t] = prior_diag + inv_v
    a.str_d_idx(2, 24, 9)

    # b[t] = (y*_t - m_{s_t}) * inv_v_{s_t} + (t==0 ? h0 * inv_s2 : 0)
    a.fsub_d(3, 8, 0)
    a.fmul_d(3, 3, 1)
    a.cbnz(9, ".sv_b_not0")
    a.ldr_d(4, 23, 0)          # h0
    a.fmadd_d(3, 4, 12, 3)
    a.label(".sv_b_not0")
    a.ldr_x(12, SP, 112)
    a.str_d_idx(3, 12, 9)

    a.add_imm(9, 9, 1)
    a.str_x(9, SP, 88)
    a.b(".sv_t_loop")

    # Draw h_{1:T} via O(T) tridiagonal band-Cholesky precision sampler!
    a.label(".sv_draw_h")
    a.mov(0, 24)               # D
    a.ldr_x(1, SP, 104)        # E
    a.ldr_x(2, SP, 112)        # b
    a.mov(3, 20)               # h_out = h_ptr
    a.mov(4, 21)               # T
    a.mov(5, 22)               # rng_ptr
    a.add(6, 2, 21, lsl=3)     # tri_scratch = b + T*8
    a.bl("sv_tridiag_sample")

    # Clamp h_t in [-16.0, 16.0] for numerical safety against extreme outliers
    a.ldr_d_lit(1, -16.0)
    a.ldr_d_lit(2, 16.0)
    a.movz(9, 0, 0)
    a.label(".sv_clamp_h")
    a.cmp(9, 21)
    a.b_cond("ge", ".sv_draw_h0")
    a.ldr_d_idx(0, 20, 9)
    a.fmax_d(0, 0, 1)
    a.fmin_d(0, 0, 2)
    a.str_d_idx(0, 20, 9)
    a.add_imm(9, 9, 1)
    a.b(".sv_clamp_h")

    # Sample h_0 | h_1, sigma2_eta, mu_h0, V_h0
    a.label(".sv_draw_h0")
    a.ldr_d(0, 23, 24)         # V_h0
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(8, 1, 0)          # inv_V_h0
    a.fadd_d(9, 8, 12)         # post_prec = inv_V_h0 + inv_s2
    a.fdiv_d(10, 1, 9)         # post_var
    a.ldr_d(2, 23, 16)         # mu_h0
    a.fmul_d(2, 2, 8)          # mu_h0 / V_h0
    a.ldr_d(3, 20, 0)          # h[0] (which is h_1)
    a.fmadd_d(2, 3, 12, 2)     # rhs
    a.fmul_d(11, 2, 10)        # post_mean
    a.fsqrt_d(10, 10)          # post_sd
    a.mov(0, 22)
    a.bl("rng_normal")
    a.fmadd_d(0, 0, 10, 11)
    a.str_d(0, 23, 0)          # store updated h0

    # Compute sum of squared innovations S = (h[0] - h0)^2 + sum_{t=1}^{T-1} (h[t] - h[t-1])^2
    a.ldr_d(1, 20, 0)
    a.fsub_d(1, 1, 0)          # h[0] - h0
    a.fmul_d(8, 1, 1)          # S
    a.movz(9, 1, 0)
    a.label(".sv_ss_loop")
    a.cmp(9, 21)
    a.b_cond("ge", ".sv_draw_s2")
    a.sub_imm(10, 9, 1)
    a.ldr_d_idx(1, 20, 9)
    a.ldr_d_idx(2, 20, 10)
    a.fsub_d(1, 1, 2)
    a.fmadd_d(8, 1, 1, 8)
    a.add_imm(9, 9, 1)
    a.b(".sv_ss_loop")

    # Sample sigma2_eta ~ IG(a_eta + T/2, b_eta + 0.5*S) = 1 / Gamma(a_post, rate=b_post)
    a.label(".sv_draw_s2")
    a.scvtf_d_x(0, 21)
    a.ldr_d_lit(1, 0.5)
    a.ldr_d(2, 23, 32)         # a_eta
    a.fmadd_d(0, 0, 1, 2)      # shape_post
    a.ldr_d(2, 23, 40)         # b_eta
    a.fmadd_d(1, 8, 1, 2)      # rate_post = b_eta + 0.5*S
    a.mov(0, 22)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)          # sigma2_eta = 1 / Gamma
    a.ldr_d_lit(1, 1e-6)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 4.0)
    a.fmin_d(0, 0, 1)
    a.str_d(0, 23, 8)          # store updated sigma2_eta

    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9, 10, 11, 12, 13), frame_bytes=FRAME_SV)
