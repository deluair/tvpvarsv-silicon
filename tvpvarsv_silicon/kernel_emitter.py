"""Complete Apple Silicon ARM64+NEON Mach-O TVP-VAR-SV kernel emitter.

Emits a single standalone macOS ARM64+NEON Mach-O executable with zero external
runtime dependencies, dispatching four binary stdin/stdout operations:
  1. OP_MATH_SELFTEST          - FP64 exp/log & PRNG/Gamma/GIG verification
  2. OP_BAND_PRECISION_SAMPLE  - O(T d^3) Chan-Eisenstat band-Cholesky precision sampler
  3. OP_SV_OMORI_SMOOTH        - O(T) Omori (10-comp) / KSC (7-comp) SV smoother
  4. OP_TVPVAR_FIT             - Full Primiceri/Del Negro-Primiceri/Chan-Eisenstat
                                 TVP-VAR-SV Gibbs engine with IG/Horseshoe/Triple-Gamma/SSVS
                                 ASIS shrinkage, time-varying IRFs, and DIC/WAIC log-likelihoods.
"""

from __future__ import annotations

import math
from pathlib import Path

from .arm64_asm import SP, Arm64Asm
from .constants import (
    OP_BAND_PRECISION_SAMPLE,
    OP_MATH_SELFTEST,
    OP_SV_OMORI_SMOOTH,
    OP_TVPVAR_FIT,
    PROTOCOL_MAGIC,
    PROTOCOL_VERSION,
    SHRINKAGE_HORSESHOE,
    SHRINKAGE_IG,
    SHRINKAGE_TRIPLE_GAMMA,
)
from .kernel_linalg import _SMALL, emit_linalg_and_sv
from .kernel_math import emit_math_and_syscalls
from .macho import emit_macho_arm64

HALF_LOG_2PI = 0.5 * math.log(2.0 * math.pi)


def emit_tvpvarsv_kernel() -> tuple[bytes, bytes]:
    """Assemble all AArch64+NEON routines and return (code_bytes, rodata_bytes)."""
    a = Arm64Asm()
    _emit_entry(a)
    emit_math_and_syscalls(a)
    emit_linalg_and_sv(a)
    _emit_op_math_selftest(a)
    _emit_op_band_precision(a)
    _emit_op_sv_omori(a)
    _emit_shrinkage_asis(a)
    _emit_irf_compute(a)
    _emit_op_tvpvar_fit(a)
    return a.assemble()


def build_macho_binary(output_path: str | Path, sign: bool = True) -> Path:
    """Emit and codesign the standalone Apple Silicon ARM64+NEON Mach-O executable."""
    code, rodata = emit_tvpvarsv_kernel()
    return emit_macho_arm64(code, rodata, output_path, sign=sign)


def _emit_entry(a: Arm64Asm) -> None:
    """Entrypoint: read 16-byte protocol header and dispatch to op handler."""
    a.label("_start")
    a.sub_imm(SP, SP, 64)
    a.mov_sp(0, SP)
    a.movz(1, 16, 0)
    a.bl("read_all")

    # Verify magic (uint32 at [SP+0])
    a.ldr_w(9, SP, 0)
    a.mov_imm64(10, PROTOCOL_MAGIC)
    a.cmp(9, 10)
    a.b_cond("eq", ".magic_ok")
    a.movz(0, 21, 0)
    a.b("sys_exit")

    a.label(".magic_ok")
    a.ldr_w(9, SP, 4)
    a.cmp_imm(9, PROTOCOL_VERSION)
    a.b_cond("ne", ".bad_protocol")
    a.ldr_w(9, SP, 8)  # op code
    a.cmp_imm(9, OP_MATH_SELFTEST)
    a.b_cond("eq", "op_math_selftest")
    a.cmp_imm(9, OP_BAND_PRECISION_SAMPLE)
    a.b_cond("eq", "op_band_precision")
    a.cmp_imm(9, OP_SV_OMORI_SMOOTH)
    a.b_cond("eq", "op_sv_omori")
    a.cmp_imm(9, OP_TVPVAR_FIT)
    a.b_cond("eq", "op_tvpvar_fit")

    a.label(".bad_protocol")
    a.movz(0, 22, 0)
    a.b("sys_exit")


def _emit_op_math_selftest(a: Arm64Asm) -> None:
    """Op 1: Verify FP64 exp, log, xoshiro256**, Marsaglia normal, Gamma, GIG."""
    # Local stack: [SP+0..31] n_exp, n_log, n_rng, seed; [SP+32..71] 5 params; [SP+80..127] rng_state
    a.label("op_math_selftest")
    a.sub_imm(SP, SP, 144)
    a.mov_sp(0, SP)
    a.movz(1, 32, 0)
    a.bl("read_all")

    a.ldr_x(19, SP, 0)    # n_exp
    a.ldr_x(20, SP, 8)    # n_log
    a.ldr_x(21, SP, 16)   # n_rng
    a.ldr_x(22, SP, 24)   # seed

    # Allocate buffer for inputs + outputs: (n_exp + n_log + 4*n_rng)*8 + 4096
    a.add(9, 19, 20)
    a.add(9, 9, 21, lsl=2)
    a.lsl_imm(9, 9, 3)
    a.add_imm(0, 9, 4096)
    a.bl("sys_mmap")
    a.mov(23, 0)          # arena base

    # Read exp_in[n_exp], log_in[n_log]
    a.add(1, 19, 20)
    a.lsl_imm(1, 1, 3)
    a.mov(0, 23)
    a.bl("read_all")

    # Read 5 f64 params into [SP+32..71]
    a.add_imm(0, SP, 32)
    a.movz(1, 40, 0)
    a.bl("read_all")

    # Compute exp_out in place over exp_in
    a.movz(24, 0, 0)
    a.label(".mst_exp")
    a.cmp(24, 19)
    a.b_cond("ge", ".mst_log_init")
    a.ldr_d_idx(0, 23, 24)
    a.bl("fn_exp")
    a.str_d_idx(0, 23, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_exp")

    # Compute log_out in place over log_in
    a.label(".mst_log_init")
    a.add(25, 23, 19, lsl=3)
    a.movz(24, 0, 0)
    a.label(".mst_log")
    a.cmp(24, 20)
    a.b_cond("ge", ".mst_rng_init")
    a.ldr_d_idx(0, 25, 24)
    a.bl("fn_log")
    a.str_d_idx(0, 25, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_log")

    # Seed RNG at SP+80
    a.label(".mst_rng_init")
    a.add_imm(26, SP, 80)
    a.mov(0, 26)
    a.mov(1, 22)
    a.bl("rng_seed")

    # u_out, z_out, g_out, gig_out sequentially after log_in
    a.add(27, 25, 20, lsl=3)  # u_out
    a.movz(24, 0, 0)
    a.label(".mst_u")
    a.cmp(24, 21)
    a.b_cond("ge", ".mst_z_init")
    a.mov(0, 26)
    a.bl("rng_uniform")
    a.str_d_idx(0, 27, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_u")

    a.label(".mst_z_init")
    a.add(27, 27, 21, lsl=3)  # z_out
    a.movz(24, 0, 0)
    a.label(".mst_z")
    a.cmp(24, 21)
    a.b_cond("ge", ".mst_g_init")
    a.mov(0, 26)
    a.bl("rng_normal")
    a.str_d_idx(0, 27, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_z")

    a.label(".mst_g_init")
    a.add(27, 27, 21, lsl=3)  # g_out
    a.movz(24, 0, 0)
    a.label(".mst_g")
    a.cmp(24, 21)
    a.b_cond("ge", ".mst_gig_init")
    a.mov(0, 26)
    a.ldr_d(0, SP, 32)
    a.ldr_d(1, SP, 40)
    a.bl("rng_gamma")
    a.str_d_idx(0, 27, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_g")

    a.label(".mst_gig_init")
    a.add(27, 27, 21, lsl=3)  # gig_out
    a.movz(24, 0, 0)
    a.label(".mst_gig")
    a.cmp(24, 21)
    a.b_cond("ge", ".mst_write")
    a.mov(0, 26)
    a.ldr_d(0, SP, 48)
    a.ldr_d(1, SP, 56)
    a.ldr_d(2, SP, 64)
    a.bl("rng_gig")
    a.str_d_idx(0, 27, 24)
    a.add_imm(24, 24, 1)
    a.b(".mst_gig")

    a.label(".mst_write")
    a.add(1, 19, 20)
    a.add(1, 1, 21, lsl=2)
    a.lsl_imm(1, 1, 3)
    a.mov(0, 23)
    a.bl("write_all")
    a.movz(0, 0, 0)
    a.b("sys_exit")


def _emit_op_band_precision(a: Arm64Asm) -> None:
    """Op 2: Standalone O(T d^3) Chan-Eisenstat band-Cholesky precision sampler."""
    # [SP+0..31]: T, d, n_samples, seed; [SP+32..79]: rng_state; [SP+80]: log_det_K
    a.label("op_band_precision")
    a.sub_imm(SP, SP, 128)
    a.mov_sp(0, SP)
    a.movz(1, 32, 0)
    a.bl("read_all")

    a.ldr_x(19, SP, 0)    # T
    a.ldr_x(20, SP, 8)    # d
    a.ldr_x(21, SP, 16)   # n_samples
    a.ldr_x(22, SP, 24)   # seed

    # Seed RNG at SP+32
    a.add_imm(0, SP, 32)
    a.mov(1, 22)
    a.bl("rng_seed")

    # Compute arena sizes:
    # dd = d*d, Td = T*d
    # D[T*dd], E[(T-1)*dd], b[Td], Ldiag[T*dd], Lsub[(T-1)*dd], tmp[dd], v[Td], mean[Td], samples[n_samples*Td]
    a.mul(23, 20, 20)     # dd
    a.mul(24, 19, 20)     # Td
    a.mul(9, 19, 23)      # T*dd
    a.lsl_imm(10, 9, 2)   # 4*T*dd (covers D, E, Ldiag, Lsub safely)
    a.add(10, 10, 23)     # + tmp[dd]
    a.add_imm(11, 21, 3)  # n_samples + 3 (b, v, mean, samples)
    a.madd(10, 11, 24, 10)
    a.lsl_imm(0, 10, 3)
    a.add_imm(0, 0, 4096)
    a.bl("sys_mmap")
    a.mov(25, 0)          # D ptr

    # Lay out pointers
    a.mul(9, 19, 23)      # T * dd
    a.sub_imm(10, 19, 1)
    a.mul(10, 10, 23)     # (T-1) * dd
    a.add(26, 25, 9, lsl=3)    # E ptr
    a.add(27, 26, 10, lsl=3)   # b ptr

    # Read D, E, b in one contiguous read_all!
    a.add(1, 9, 10)
    a.add(1, 1, 24)
    a.lsl_imm(1, 1, 3)
    a.mov(0, 25)
    a.bl("read_all")

    # Remaining pointers saved on stack [SP+88..120]
    a.add(9, 27, 24, lsl=3)    # Ldiag
    a.mul(10, 19, 23)
    a.add(11, 9, 10, lsl=3)    # Lsub
    a.add(12, 11, 10, lsl=3)   # tmp_dd
    a.add(13, 12, 23, lsl=3)   # v
    a.add(14, 13, 24, lsl=3)   # mean
    a.add(15, 14, 24, lsl=3)   # samples
    a.str_x(9, SP, 88)
    a.str_x(11, SP, 96)
    a.str_x(12, SP, 104)
    a.str_x(13, SP, 112)
    a.str_x(14, SP, 120)
    # Wait: SP+120 is fine (128 bytes allocated); put samples in x22 (seed no longer needed!)
    a.mov(22, 15)

    # 1. Factor K = L L^T
    a.mov(0, 25)               # D
    a.mov(1, 26)               # E
    a.ldr_x(2, SP, 88)         # Ldiag
    a.ldr_x(3, SP, 96)         # Lsub
    a.mov(4, 19)               # T
    a.mov(5, 20)               # d
    a.ldr_x(6, SP, 104)        # tmp_dd
    a.bl("band_precision_factor")
    a.str_d(0, SP, 80)         # log_det_K

    # 2. Forward solve L * v = b
    a.ldr_x(0, SP, 88)
    a.ldr_x(1, SP, 96)
    a.mov(2, 27)
    a.ldr_x(3, SP, 112)
    a.mov(4, 19)
    a.mov(5, 20)
    a.bl("band_forward_solve")

    # 3. Backward solve L^T * mean = v
    a.ldr_x(0, SP, 88)
    a.ldr_x(1, SP, 96)
    a.ldr_x(2, SP, 112)
    a.ldr_x(3, SP, 120)
    a.mov(4, 19)
    a.mov(5, 20)
    a.bl("band_backward_solve")

    # 4. Draw n_samples independent trajectories
    a.movz(28, 0, 0)  # s = 0
    a.label(".obp_samp")
    a.cmp(28, 21)
    a.b_cond("ge", ".obp_write")
    a.ldr_x(0, SP, 88)
    a.ldr_x(1, SP, 96)
    a.ldr_x(2, SP, 112)
    a.mul(9, 28, 24)
    a.add(3, 22, 9, lsl=3)     # &samples[s * Td]
    a.mov(4, 19)
    a.mov(5, 20)
    a.add_imm(6, SP, 32)       # rng_ptr
    a.bl("band_draw_from_v")
    a.add_imm(28, 28, 1)
    a.b(".obp_samp")

    # Write log_det_K (8 bytes), then mean + samples ((1 + n_samples)*Td*8 bytes)
    a.label(".obp_write")
    a.add_imm(0, SP, 80)
    a.movz(1, 8, 0)
    a.bl("write_all")
    a.ldr_x(0, SP, 120)        # mean (immediately followed by samples!)
    a.add_imm(1, 21, 1)
    a.mul(1, 1, 24)
    a.lsl_imm(1, 1, 3)
    a.bl("write_all")
    a.movz(0, 0, 0)
    a.b("sys_exit")


def _emit_op_sv_omori(a: Arm64Asm) -> None:
    """Op 3: Standalone Omori (10-comp) / KSC (7-comp) auxiliary-mixture SV smoother."""
    # Stack frame (256 bytes):
    #   [SP+0..39]   T, n_draws, burn, mix_type, seed (5 x u64)
    #   [SP+40..79]  mu_h0, V_h0, a_eta, b_eta, offset (5 x f64)
    #   [SP+80..127] rng_state (48 bytes)
    #   [SP+128..183] sv_state (56 bytes: h0, sigma2_eta, mu_h0, V_h0, a_eta, b_eta, offset)
    #   [SP+184..231] pointers: u_ptr, h_ptr, scratch, out_base, h_mean, h_var
    a.label("op_sv_omori")
    a.sub_imm(SP, SP, 256)
    a.mov_sp(0, SP)
    a.movz(1, 80, 0)
    a.bl("read_all")

    a.ldr_x(19, SP, 0)    # T
    a.ldr_x(20, SP, 8)    # n_draws
    a.ldr_x(21, SP, 16)   # burn
    a.ldr_x(22, SP, 24)   # mix_type
    a.ldr_x(23, SP, 32)   # seed

    # Seed RNG
    a.add_imm(0, SP, 80)
    a.mov(1, 23)
    a.bl("rng_seed")

    # Initialize sv_state at SP+128
    a.ldr_d(0, SP, 40)    # mu_h0
    a.str_d(0, SP, 128)   # h0 = mu_h0
    a.ldr_d_lit(1, 0.05)
    a.str_d(1, SP, 136)   # sigma2_eta = 0.05
    a.str_d(0, SP, 144)   # mu_h0
    a.ldr_d(2, SP, 48)
    a.str_d(2, SP, 152)   # V_h0
    a.ldr_d(2, SP, 56)
    a.str_d(2, SP, 160)   # a_eta
    a.ldr_d(2, SP, 64)
    a.str_d(2, SP, 168)   # b_eta
    a.ldr_d(2, SP, 72)
    a.str_d(2, SP, 176)  # offset

    # Arena: u[T], h[T], scratch[6*T], y_star[T], h_mean[T], h_var[T], s2_draws[n_draws], h0_draws[n_draws], ll_draws[n_draws]
    a.movz(9, 11, 0)
    a.mul(10, 19, 9)  # 11*T
    a.add(10, 10, 20)
    a.add(10, 10, 20, lsl=1)  # + 3*n_draws
    a.lsl_imm(0, 10, 3)
    a.add_imm(0, 0, 4096)
    a.bl("sys_mmap")
    a.mov(24, 0)          # u_ptr
    a.add(25, 24, 19, lsl=3)  # h_ptr
    a.add(26, 25, 19, lsl=3)  # scratch (6*T)
    a.movz(9, 6, 0)
    a.mul(9, 9, 19)
    a.add(27, 26, 9, lsl=3)
    a.add(27, 27, 19, lsl=3)  # out_base = h_mean[T], h_var[T], s2[nd], h0[nd], ll[nd]

    # Read u[T]
    a.mov(0, 24)
    a.lsl_imm(1, 19, 3)
    a.bl("read_all")

    # Initialize h[t] = log(u[t]^2 + offset)
    a.movz(28, 0, 0)
    a.label(".osv_init_h")
    a.cmp(28, 19)
    a.b_cond("ge", ".osv_zero_out")
    a.ldr_d_idx(0, 24, 28)
    a.fmul_d(0, 0, 0)
    a.ldr_d(1, SP, 176)
    a.fadd_d(0, 0, 1)
    a.bl("fn_log")
    a.str_d_idx(0, 25, 28)
    a.sub(10, 27, 19, lsl=3)
    a.str_d_idx(0, 10, 28)
    a.add_imm(28, 28, 1)
    a.b(".osv_init_h")

    # Zero h_mean[T] and h_var[T]
    a.label(".osv_zero_out")
    a.mov(0, 27)
    a.lsl_imm(1, 19, 1)
    a.bl("neon_zero_f64")

    # Run total_iters = burn + n_draws
    a.add(23, 21, 20)     # x23 = total_iters
    a.movz(28, 0, 0)      # iter = 0
    a.label(".osv_loop")
    a.cmp(28, 23)
    a.b_cond("ge", ".osv_finalize")

    a.sub(0, 27, 19, lsl=3)  # cached log squared residuals
    a.movz(7, 1, 0)
    a.mov(1, 25)
    a.mov(2, 19)
    a.mov(3, 22)
    a.add_imm(4, SP, 80)
    a.add_imm(5, SP, 128)
    a.mov(6, 26)
    a.bl("sv_omori_step")

    # If iter >= burn: accumulate moments & draws
    a.cmp(28, 21)
    a.b_cond("lt", ".osv_next")
    a.sub(9, 28, 21)      # s = iter - burn
    a.str_x(9, SP, 184)

    # h_mean[t] += h[t], h_var[t] += h[t]^2, and compute exact Gaussian loglik
    a.add(10, 27, 19, lsl=3)  # h_var ptr
    a.zero_v(20)              # compensated log likelihood
    a.ldr_d_lit(8, 0.0)       # loglik
    a.ldr_d_lit(9, -HALF_LOG_2PI)
    a.ldr_d_lit(10, -0.5)
    a.movz(11, 0, 0)          # t = 0
    a.str_x(11, SP, 192)
    a.label(".osv_acc_t")
    a.ldr_x(11, SP, 192)
    a.cmp(11, 19)
    a.b_cond("ge", ".osv_store_s")
    a.ldr_d_idx(11, 25, 11)   # d11 = h[t]
    a.ldr_d_idx(1, 27, 11)    # h_mean[t]
    a.fadd_d(1, 1, 11)
    a.str_d_idx(1, 27, 11)
    a.add(10, 27, 19, lsl=3)
    a.ldr_d_idx(2, 10, 11)    # h_var[t]
    a.fmadd_d(2, 11, 11, 2)
    a.str_d_idx(2, 10, 11)
    # ll += -0.5*log(2pi) - 0.5*h[t] - 0.5*u[t]^2 * exp(-h[t])
    a.fneg_d(0, 11)
    a.bl("fn_exp")            # d0 = exp(-h[t])
    a.ldr_x(11, SP, 192)
    a.ldr_d_idx(1, 24, 11)    # u[t]
    a.fmul_d(1, 1, 1)
    a.fmul_d(0, 0, 1)         # u^2 * exp(-h)
    a.fadd_d(0, 0, 11)  # h + u^2 * exp(-h)
    a.fmadd_d(0, 0, 10, 9)
    a.fsub_d(0, 0, 20)
    a.fadd_d(1, 8, 0)
    a.fsub_d(20, 1, 8)
    a.fsub_d(20, 20, 0)
    a.fmov_d(8, 1)
    a.add_imm(11, 11, 1)
    a.str_x(11, SP, 192)
    a.b(".osv_acc_t")

    a.label(".osv_store_s")
    a.ldr_x(9, SP, 184)       # s
    a.add(10, 27, 19, lsl=4)  # s2_draws = out_base + 2*T*8
    a.ldr_d(0, SP, 136)       # sigma2_eta
    a.str_d_idx(0, 10, 9)
    a.add(10, 10, 20, lsl=3)  # h0_draws
    a.ldr_d(0, SP, 128)       # h0
    a.str_d_idx(0, 10, 9)
    a.add(10, 10, 20, lsl=3)  # ll_draws
    a.str_d_idx(8, 10, 9)

    a.label(".osv_next")
    a.add_imm(28, 28, 1)
    a.b(".osv_loop")

    # Convert sums to mean and variance
    a.label(".osv_finalize")
    a.scvtf_d_x(8, 20)        # n_draws
    a.ldr_d_lit(9, 1.0)
    a.fdiv_d(8, 9, 8)         # inv_n
    a.add(10, 27, 19, lsl=3)  # h_var
    a.ldr_d_lit(9, 0.0)
    a.movz(11, 0, 0)
    a.label(".osv_fin_t")
    a.cmp(11, 19)
    a.b_cond("ge", ".osv_write")
    a.ldr_d_idx(0, 27, 11)
    a.fmul_d(0, 0, 8)         # mean
    a.str_d_idx(0, 27, 11)
    a.ldr_d_idx(1, 10, 11)
    a.fmul_d(1, 1, 8)         # E[h^2]
    a.fmsub_d(1, 0, 0, 1)     # E[h^2] - mean^2
    a.fmax_d(1, 1, 9)
    a.str_d_idx(1, 10, 11)
    a.add_imm(11, 11, 1)
    a.b(".osv_fin_t")

    # Write (2*T + 3*n_draws)*8 bytes from out_base
    a.label(".osv_write")
    a.lsl_imm(1, 19, 1)
    a.add(1, 1, 20)
    a.add(1, 1, 20, lsl=1)
    a.lsl_imm(1, 1, 3)
    a.mov(0, 27)
    a.bl("write_all")
    a.movz(0, 0, 0)
    a.b("sys_exit")


def _emit_shrinkage_asis(a: Arm64Asm) -> None:
    """Emit update_eq_params: exact IG, or full ASIS (NCP+CP) for Horseshoe/Triple-Gamma/SSVS.

    Signature: update_eq_params(x0=ctx_ptr)
    ctx_ptr points to a 256-byte descriptor struct for the active equation:
      [0]   T_eff (u64)         [8]   d (u64)              [16] shrinkage_mode (u64)
      [24]  rng_ptr             [32]  hyper_ptr (16 f64)   [40] X_i (T*d)
      [48]  y_i (T)             [56]  h_i (T)              [64] theta (T*d)
      [72]  theta0 (d)          [80]  mu0 (d)              [88] omega (d)
      [96]  q (d)               [104] psi (d)              [112] aux1 (d: lam2 / tlam / gamma)
      [120] aux2 (d: nu)        [128] glob1_ptr (tau2/phi/pi) [136] glob2_ptr (xi)
      [144] ncp_P (4*d*d)       [152] ncp_L (4*d*d)        [160] ncp_r (2*d)
      [168] ncp_v (2*d)         [176] ncp_alpha (2*d)      [184] ncp_z (2*d)

    hyper_ptr layout (16 x f64 = 128 bytes):
      [0]  v0_prior    [8]  a_q        [16] b_q        [24] tg_a
      [32] tg_c        [40] tg_d1      [48] tg_d2      [56] ssvs_tau0
      [64] ssvs_tau1   [72] ssvs_a_pi  [80] ssvs_b_pi  [88] sv_a_eta
      [96] sv_b_eta    [104] sv_mu_h0  [112] sv_v_h0   [120] sv_offset
    """
    FRAME = 128
    a.label("update_eq_params")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9, 10, 11, 12, 13), frame_bytes=FRAME)
    a.mov(19, 0)           # ctx_ptr
    a.ldr_x(20, 19, 0)     # T
    a.ldr_x(21, 19, 8)     # d
    a.ldr_x(22, 19, 16)    # shrinkage_mode
    a.ldr_x(23, 19, 24)    # rng_ptr
    a.ldr_x(24, 19, 32)    # hyper_ptr

    a.cmp_imm(22, SHRINKAGE_IG)
    a.b_cond("ne", ".sh_asis_ncp")

    # ---------------- Mode 0: Inverse-Gamma (Primiceri / Chan-Eisenstat baseline) ----------------
    # 1. Sample theta0[j] | theta[0,j], q[j], mu0[j], v0
    # 2. Sample q[j] ~ IG(a_q + T/2, b_q + 0.5*S_j), set omega[j]=sqrt(q[j]), psi[j]=q[j], aux1[j]=q[j]
    a.ldr_d(8, 24, 0)      # v0
    a.ldr_d_lit(9, 1.0)
    a.fdiv_d(8, 9, 8)      # d8 = inv_v0
    a.movz(25, 0, 0)       # j = 0
    a.label(".sh_ig_j")
    a.cmp(25, 21)
    a.b_cond("ge", ".sh_ret")

    a.ldr_x(26, 19, 96)    # q ptr
    a.ldr_d_idx(0, 26, 25) # q[j]
    a.ldr_d_lit(1, 1e-12)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(9, 1, 0)      # d9 = inv_q

    a.fadd_d(10, 8, 9)     # post_prec = inv_v0 + inv_q
    a.fdiv_d(10, 1, 10)    # post_var
    a.ldr_x(27, 19, 80)    # mu0
    a.ldr_d_idx(2, 27, 25)
    a.fmul_d(2, 2, 8)      # mu0[j] / v0
    a.ldr_x(27, 19, 64)    # theta
    a.ldr_d_idx(3, 27, 25) # theta[0, j]
    a.fmadd_d(2, 3, 9, 2)
    a.fmul_d(11, 2, 10)    # post_mean
    a.fsqrt_d(10, 10)      # post_sd
    a.mov(0, 23)
    a.bl("rng_normal")
    a.fmadd_d(11, 0, 10, 11)   # new theta0[j]
    a.ldr_x(27, 19, 72)    # theta0
    a.str_d_idx(11, 27, 25)

    # S_j = (theta[0,j] - theta0[j])^2 + sum_{t=1}^{T-1} (theta[t,j] - theta[t-1,j])^2
    a.ldr_x(27, 19, 64)    # theta
    a.ldr_d_idx(0, 27, 25) # theta[0, j]
    a.fsub_d(1, 0, 11)
    a.fmul_d(12, 1, 1)     # S_j
    a.movz(9, 1, 0)        # t = 1
    a.label(".sh_ig_ss")
    a.cmp(9, 20)
    a.b_cond("ge", ".sh_ig_drawq")
    a.mul(10, 9, 21)
    a.add(10, 10, 25)
    a.ldr_d_idx(1, 27, 10) # theta[t, j]
    a.fsub_d(2, 1, 0)      # theta[t,j] - theta[t-1,j]
    a.fmadd_d(12, 2, 2, 12)
    a.fmov_d(0, 1)
    a.add_imm(9, 9, 1)
    a.b(".sh_ig_ss")

    a.label(".sh_ig_drawq")
    a.scvtf_d_x(0, 20)
    a.ldr_d_lit(1, 0.5)
    a.ldr_d(2, 24, 8)      # a_q
    a.fmadd_d(0, 0, 1, 2)  # a_q + T/2
    a.ldr_d(2, 24, 16)     # b_q
    a.fmadd_d(1, 12, 1, 2) # b_q + 0.5*S_j
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)
    a.ldr_d_lit(1, 1e-12)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 10.0)
    a.fmin_d(0, 0, 1)
    a.ldr_x(26, 19, 96)    # q
    a.str_d_idx(0, 26, 25)
    a.ldr_x(26, 19, 104)   # psi
    a.str_d_idx(0, 26, 25)
    a.ldr_x(26, 19, 112)   # aux1 (for reporting)
    a.str_d_idx(0, 26, 25)
    a.fsqrt_d(0, 0)
    a.ldr_x(26, 19, 88)    # omega
    a.str_d_idx(0, 26, 25)

    a.add_imm(25, 25, 1)
    a.b(".sh_ig_j")

    # ---------------- Modes 1, 2, 3: Full ASIS (NCP + CP GIG) + Hierarchical Shrinkage ----------------
    a.label(".sh_asis_ncp")
    a.lsl_imm(25, 21, 1)   # m = 2*d
    # Zero P[m*m] and r[m]
    a.ldr_x(0, 19, 144)    # ncp_P
    a.mul(1, 25, 25)
    a.bl("neon_zero_f64")
    a.ldr_x(0, 19, 160)    # ncp_r
    a.mov(1, 25)
    a.bl("neon_zero_f64")

    # Prior precision on alpha = [theta0; omega]:
    #   P[j, j] = 1/v0, r[j] = mu0[j]/v0
    #   P[d+j, d+j] = 1/max(psi[j], 1e-10)
    a.ldr_d(8, 24, 0)      # v0
    a.ldr_d_lit(9, 1.0)
    a.fdiv_d(8, 9, 8)      # inv_v0
    a.ldr_x(26, 19, 144)   # P
    a.ldr_x(27, 19, 160)   # r
    a.movz(9, 0, 0)        # j = 0
    a.label(".sh_ncp_prior")
    a.cmp(9, 21)
    a.b_cond("ge", ".sh_ncp_lik")
    # P[j, j] = inv_v0
    a.mul(10, 9, 25)
    a.add(10, 10, 9)
    a.str_d_idx(8, 26, 10)
    # r[j] = mu0[j] * inv_v0
    a.ldr_x(11, 19, 80)    # mu0
    a.ldr_d_idx(0, 11, 9)
    a.fmul_d(0, 0, 8)
    a.str_d_idx(0, 27, 9)
    # P[d+j, d+j] = 1 / max(psi[j], 1e-10)
    a.ldr_x(11, 19, 104)   # psi
    a.ldr_d_idx(0, 11, 9)
    a.ldr_d_lit(1, 1e-10)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)
    a.add(12, 9, 21)       # d + j
    a.mul(10, 12, 25)
    a.add(10, 10, 12)
    a.str_d_idx(0, 26, 10)
    a.add_imm(9, 9, 1)
    a.b(".sh_ncp_prior")

    # Accumulate likelihood over t = 0..T-1 into P and r using NEON outer_add & axpy_add
    a.label(".sh_ncp_lik")
    a.movz(26, 0, 0)       # t = 0
    a.label(".sh_ncp_t")
    a.cmp(26, 20)
    a.b_cond("ge", ".sh_ncp_solve")

    # w_t = exp(-h[t])
    a.ldr_x(9, 19, 56)     # h_i
    a.ldr_d_idx(0, 9, 26)
    a.fneg_d(0, 0)
    a.bl("fn_exp")
    a.fmov_d(8, 0)         # d8 = w_t

    # Build z_t[0..2d-1] at ncp_z:
    #   z_t[j]   = X[t, j]
    #   z_t[d+j] = X[t, j] * (theta[t, j] - theta0[j]) / omega[j]
    a.ldr_x(9, 19, 40)     # X_i
    a.ldr_x(10, 19, 64)    # theta
    a.ldr_x(11, 19, 72)    # theta0
    a.ldr_x(12, 19, 88)    # omega
    a.ldr_x(13, 19, 184)   # ncp_z
    a.mul(14, 26, 21)      # t * d
    a.movz(15, 0, 0)       # j = 0
    a.label(".sh_ncp_zt")
    a.cmp(15, 21)
    a.b_cond("ge", ".sh_ncp_outer")
    a.add(27, 14, 15)      # t*d + j
    a.ldr_d_idx(0, 9, 27)  # X[t, j]
    a.str_d_idx(0, 13, 15) # z_t[j]
    a.ldr_d_idx(1, 10, 27) # theta[t, j]
    a.ldr_d_idx(2, 11, 15) # theta0[j]
    a.fsub_d(1, 1, 2)
    a.ldr_d_idx(3, 12, 15) # omega[j]
    a.fdiv_d(1, 1, 3)      # tilde_theta[t, j]
    a.fmul_d(0, 0, 1)
    a.add(27, 15, 21)      # d + j
    a.str_d_idx(0, 13, 27) # z_t[d+j]
    a.add_imm(15, 15, 1)
    a.b(".sh_ncp_zt")

    a.label(".sh_ncp_outer")
    # P += w_t * z_t * z_t^T
    a.ldr_x(0, 19, 144)    # P
    a.ldr_x(1, 19, 184)    # z_t
    a.fmov_d(0, 8)
    a.mov(2, 25)           # 2*d
    a.bl("neon_outer_add_fast")
    # r += (w_t * y[t]) * z_t
    a.ldr_x(9, 19, 48)     # y_i
    a.ldr_d_idx(0, 9, 26)
    a.fmul_d(0, 0, 8)
    a.ldr_x(0, 19, 160)    # r
    a.ldr_x(1, 19, 184)    # z_t
    a.mov(2, 25)
    a.bl("neon_axpy_add")

    a.add_imm(26, 26, 1)
    a.b(".sh_ncp_t")

    # Solve and sample alpha_new ~ N(P^-1 r, P^-1)
    a.label(".sh_ncp_solve")
    a.ldr_x(0, 19, 144)    # P
    a.ldr_x(1, 19, 152)    # L
    a.mov(2, 25)           # m = 2*d
    a.bl("neon_chol_d")
    a.ldr_x(0, 19, 152)    # L
    a.ldr_x(1, 19, 160)    # r
    a.ldr_x(2, 19, 168)    # v
    a.mov(3, 25)
    a.bl("neon_trsv_lower")
    # Draw z ~ N(0, I_m) into alpha
    a.ldr_x(26, 19, 176)   # ncp_alpha
    a.movz(27, 0, 0)
    a.label(".sh_ncp_zdraw")
    a.cmp(27, 25)
    a.b_cond("ge", ".sh_ncp_bwd")
    a.mov(0, 23)
    a.bl("rng_normal")
    a.str_d_idx(0, 26, 27)
    a.add_imm(27, 27, 1)
    a.b(".sh_ncp_zdraw")

    a.label(".sh_ncp_bwd")
    a.mov(0, 26)
    a.ldr_x(1, 19, 168)    # v
    a.mov(2, 26)
    a.mov(3, 25)
    a.bl("neon_vec_add")
    a.ldr_x(0, 19, 152)    # L
    a.mov(1, 26)
    a.mov(2, 26)
    a.mov(3, 25)
    a.bl("neon_trsv_upper_t")

    # Reconstruct CP theta[t,j] = theta0_new[j] + omega_new[j] * (theta[t,j] - theta0_old[j]) / omega_old[j]
    # Also update theta0[j] = theta0_new[j]
    a.ldr_x(9, 19, 64)     # theta
    a.ldr_x(10, 19, 72)    # theta0
    a.ldr_x(11, 19, 88)    # omega
    a.ldr_x(12, 19, 176)   # alpha_new
    a.movz(13, 0, 0)       # j = 0
    a.label(".sh_recon_j")
    a.cmp(13, 21)
    a.b_cond("ge", ".sh_cp_gig")
    a.ldr_d_idx(0, 10, 13)     # theta0_old
    a.ldr_d_idx(1, 11, 13)     # omega_old
    a.ldr_d_idx(2, 12, 13)     # theta0_new
    a.add(14, 13, 21)
    a.ldr_d_idx(3, 12, 14)     # omega_new
    a.fdiv_d(4, 3, 1)          # ratio = omega_new / omega_old
    a.str_d_idx(2, 10, 13)     # theta0[j] = theta0_new
    a.movz(15, 0, 0)           # t = 0
    a.label(".sh_recon_t")
    a.cmp(15, 20)
    a.b_cond("ge", ".sh_recon_j_next")
    a.mul(27, 15, 21)
    a.add(27, 27, 13)
    a.ldr_d_idx(5, 9, 27)      # theta[t, j]
    a.fsub_d(5, 5, 0)          # theta - theta0_old
    a.fmadd_d(5, 5, 4, 2)      # theta0_new + ratio*(theta - theta0_old)
    a.str_d_idx(5, 9, 27)
    a.add_imm(15, 15, 1)
    a.b(".sh_recon_t")
    a.label(".sh_recon_j_next")
    a.add_imm(13, 13, 1)
    a.b(".sh_recon_j")

    # CP interweaving step (Bitto & Frühwirth-Schnatter 2019):
    # Draw q[j] ~ GIG((1 - T)/2, 1/max(psi[j], 1e-10), max(S_j, 1e-14)), omega[j] = +-sqrt(q[j])
    a.label(".sh_cp_gig")
    a.movz(9, 1, 0)
    a.sub(9, 9, 20)        # 1 - T
    a.scvtf_d_x(8, 9)
    a.ldr_d_lit(9, 0.5)
    a.fmul_d(8, 8, 9)      # d8 = (1 - T)/2

    a.movz(25, 0, 0)       # j = 0
    a.label(".sh_gig_j")
    a.cmp(25, 21)
    a.b_cond("ge", ".sh_hyper")
    # Compute S_j
    a.ldr_x(9, 19, 64)     # theta
    a.ldr_x(10, 19, 72)    # theta0
    a.ldr_d_idx(0, 9, 25)  # theta[0, j]
    a.ldr_d_idx(1, 10, 25) # theta0[j]
    a.fsub_d(1, 0, 1)
    a.fmul_d(9, 1, 1)      # d9 = S_j
    a.movz(11, 1, 0)
    a.label(".sh_gig_ss")
    a.cmp(11, 20)
    a.b_cond("ge", ".sh_gig_call")
    a.mul(12, 11, 21)
    a.add(12, 12, 25)
    a.ldr_d_idx(1, 9, 12)
    a.fsub_d(2, 1, 0)
    a.fmadd_d(9, 2, 2, 9)
    a.fmov_d(0, 1)
    a.add_imm(11, 11, 1)
    a.b(".sh_gig_ss")

    a.label(".sh_gig_call")
    a.ldr_x(10, 19, 104)   # psi
    a.ldr_d_idx(1, 10, 25)
    a.ldr_d_lit(2, 1e-10)
    a.fmax_d(1, 1, 2)
    a.ldr_d_lit(2, 1.0)
    a.fdiv_d(1, 2, 1)      # a = 1 / psi[j]
    a.ldr_d_lit(2, 1e-14)
    a.fmax_d(2, 9, 2)      # b = max(S_j, 1e-14)
    a.fmov_d(0, 8)         # p = (1 - T)/2
    a.mov(0, 23)           # rng_ptr
    a.bl("rng_gig")
    a.ldr_d_lit(1, 1e-12)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 10.0)
    a.fmin_d(10, 0, 1)     # d10 = q[j]
    a.ldr_x(11, 19, 96)    # q
    a.str_d_idx(10, 11, 25)
    # omega[j] = (+1 or -1) * sqrt(q[j])
    a.fsqrt_d(10, 10)
    a.mov(0, 23)
    a.bl("rng_u64")
    a.tst_bit0(0)
    a.b_cond("eq", ".sh_sign_pos")
    a.fneg_d(10, 10)
    a.label(".sh_sign_pos")
    a.ldr_x(11, 19, 88)    # omega
    a.str_d_idx(10, 11, 25)
    a.add_imm(25, 25, 1)
    a.b(".sh_gig_j")

    # ---------------- Shrinkage Hyperparameter Updates ----------------
    a.label(".sh_hyper")
    a.cmp_imm(22, SHRINKAGE_HORSESHOE)
    a.b_cond("eq", ".sh_hs")
    a.cmp_imm(22, SHRINKAGE_TRIPLE_GAMMA)
    a.b_cond("eq", ".sh_tg")
    a.b(".sh_ssvs")

    # --- Mode 1: Horseshoe (Makalic & Schmidt 2016) ---
    a.label(".sh_hs")
    # aux1 = lam2[d], aux2 = nu[d], glob1 = tau2, glob2 = xi
    a.ldr_x(26, 19, 128)   # &tau2
    a.ldr_d(8, 26, 0)      # d8 = tau2
    a.ldr_d_lit(9, 0.0)    # d9 = sum_j (q[j] / lam2[j])
    a.movz(25, 0, 0)       # j = 0
    a.label(".sh_hs_j")
    a.cmp(25, 21)
    a.b_cond("ge", ".sh_hs_tau")
    # lam2[j] ~ IG(1, 1/nu[j] + q[j]/(2*tau2))
    a.ldr_x(10, 19, 120)   # nu
    a.ldr_d_idx(1, 10, 25)
    a.ldr_d_lit(2, 1.0)
    a.fdiv_d(1, 2, 1)      # 1/nu[j]
    a.ldr_x(10, 19, 96)    # q
    a.ldr_d_idx(3, 10, 25)
    a.fadd_d(4, 8, 8)      # 2*tau2
    a.fdiv_d(3, 3, 4)
    a.fadd_d(1, 1, 3)      # rate = 1/nu + q/(2*tau2)
    a.ldr_d_lit(0, 1.0)    # shape = 1.0
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(10, 1, 0)     # d10 = lam2[j]
    a.ldr_d_lit(2, 1e-10)
    a.fmax_d(10, 10, 2)
    a.ldr_d_lit(2, 1e6)
    a.fmin_d(10, 10, 2)
    a.ldr_x(11, 19, 112)   # aux1 = lam2
    a.str_d_idx(10, 11, 25)
    # nu[j] ~ IG(1, 1 + 1/lam2[j])
    a.ldr_d_lit(0, 1.0)
    a.fdiv_d(1, 0, 10)
    a.fadd_d(1, 1, 0)
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)
    a.ldr_x(11, 19, 120)   # aux2 = nu
    a.str_d_idx(0, 11, 25)
    # sum += q[j] / lam2[j]
    a.ldr_x(11, 19, 96)
    a.ldr_d_idx(0, 11, 25)
    a.fdiv_d(0, 0, 10)
    a.fadd_d(9, 9, 0)
    a.add_imm(25, 25, 1)
    a.b(".sh_hs_j")

    a.label(".sh_hs_tau")
    # tau2 ~ IG((d+1)/2, 1/xi + 0.5 * sum)
    a.add_imm(9, 21, 1)
    a.scvtf_d_x(0, 9)
    a.ldr_d_lit(1, 0.5)
    a.fmul_d(0, 0, 1)      # (d+1)/2
    a.ldr_x(27, 19, 136)   # &xi
    a.ldr_d(2, 27, 0)
    a.ldr_d_lit(3, 1.0)
    a.fdiv_d(2, 3, 2)      # 1/xi
    a.fmadd_d(1, 9, 1, 2)  # 1/xi + 0.5*sum
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(8, 1, 0)      # tau2
    a.ldr_d_lit(2, 1e-10)
    a.fmax_d(8, 8, 2)
    a.ldr_d_lit(2, 1e3)
    a.fmin_d(8, 8, 2)
    a.str_d(8, 26, 0)
    # xi ~ IG(1, 1 + 1/tau2)
    a.ldr_d_lit(0, 1.0)
    a.fdiv_d(1, 0, 8)
    a.fadd_d(1, 1, 0)
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)
    a.str_d(0, 27, 0)
    # psi[j] = lam2[j] * tau2
    a.ldr_x(10, 19, 112)   # lam2
    a.ldr_x(11, 19, 104)   # psi
    a.movz(9, 0, 0)
    a.label(".sh_hs_psi")
    a.cmp(9, 21)
    a.b_cond("ge", ".sh_ret")
    a.ldr_d_idx(0, 10, 9)
    a.fmul_d(0, 0, 8)
    a.str_d_idx(0, 11, 9)
    a.add_imm(9, 9, 1)
    a.b(".sh_hs_psi")

    # --- Mode 2: Triple-Gamma (Cadonna, Frühwirth-Schnatter & Knaus 2020) ---
    a.label(".sh_tg")
    # aux1 = tlam[d], glob1 = phi; hyper: tg_a=[24], tg_c=[32], tg_d1=[40], tg_d2=[48]
    a.ldr_d(8, 24, 24)     # a_xi
    a.ldr_d(9, 24, 32)     # c_xi
    a.ldr_x(26, 19, 128)   # &phi
    a.ldr_d(10, 26, 0)     # phi
    a.ldr_d_lit(11, 0.0)   # sum_tlam
    a.movz(25, 0, 0)       # j = 0
    a.label(".sh_tg_j")
    a.cmp(25, 21)
    a.b_cond("ge", ".sh_tg_phi")
    # psi[j] ~ GIG(a_xi - 0.5, 2*tlam[j], max(q[j], 1e-14))
    a.ldr_d_lit(0, 0.5)
    a.fsub_d(0, 8, 0)      # a_xi - 0.5
    a.ldr_x(10, 19, 112)   # tlam
    a.ldr_d_idx(1, 10, 25)
    a.fadd_d(1, 1, 1)      # 2 * tlam[j]
    a.ldr_x(10, 19, 96)    # q
    a.ldr_d_idx(2, 10, 25)
    a.ldr_d_lit(3, 1e-14)
    a.fmax_d(2, 2, 3)
    a.mov(0, 23)
    a.bl("rng_gig")
    a.ldr_d_lit(1, 1e-10)
    a.fmax_d(12, 0, 1)
    a.ldr_d_lit(1, 1e4)
    a.fmin_d(12, 12, 1)
    a.ldr_x(10, 19, 104)   # psi
    a.str_d_idx(12, 10, 25)
    # tlam[j] ~ Gamma(a_xi + c_xi, psi[j] + phi)
    a.fadd_d(0, 8, 9)      # a_xi + c_xi
    a.fadd_d(1, 12, 10)    # psi[j] + phi
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1e-10)
    a.fmax_d(0, 0, 1)
    a.ldr_x(10, 19, 112)   # tlam
    a.str_d_idx(0, 10, 25)
    a.fadd_d(11, 11, 0)
    a.add_imm(25, 25, 1)
    a.b(".sh_tg_j")

    a.label(".sh_tg_phi")
    # phi ~ Gamma(d * c_xi + d1, d2 + sum_tlam)
    a.scvtf_d_x(0, 21)
    a.ldr_d(1, 24, 40)     # d1
    a.fmadd_d(0, 0, 9, 1)  # d*c_xi + d1
    a.ldr_d(1, 24, 48)     # d2
    a.fadd_d(1, 1, 11)     # d2 + sum_tlam
    a.mov(0, 23)
    a.bl("rng_gamma")
    a.ldr_d_lit(1, 1e-8)
    a.fmax_d(0, 0, 1)
    a.str_d(0, 26, 0)
    a.b(".sh_ret")

    # --- Mode 3: SSVS (George & McCulloch 1993 / Belmonte-Koop-Korobilis 2014) ---
    a.label(".sh_ssvs")
    # aux1 = gamma[d] (0.0 or 1.0), glob1 = pi
    # hyper: tau0=[56], tau1=[64], a_pi=[72], b_pi=[80]
    a.ldr_d(8, 24, 56)     # tau0
    a.fmul_d(8, 8, 8)      # d8 = tau0^2
    a.ldr_d(9, 24, 64)     # tau1
    a.fmul_d(9, 9, 9)      # d9 = tau1^2
    a.ldr_x(26, 19, 128)   # &pi
    a.ldr_d(10, 26, 0)     # pi
    # Precompute log_odds_base = log(pi/(1-pi)) + 0.5*log(tau0^2/tau1^2)
    a.ldr_d_lit(1, 1.0)
    a.fsub_d(1, 1, 10)
    a.fdiv_d(0, 10, 1)
    a.bl("fn_log")
    a.fmov_d(11, 0)        # log(pi/(1-pi))
    a.fdiv_d(0, 8, 9)
    a.bl("fn_log")
    a.ldr_d_lit(1, 0.5)
    a.fmadd_d(11, 0, 1, 11) # d11 = log_odds_base
    # d12 = 0.5 * (1/tau0^2 - 1/tau1^2)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(2, 1, 8)
    a.fdiv_d(3, 1, 9)
    a.fsub_d(12, 2, 3)
    a.ldr_d_lit(1, 0.5)
    a.fmul_d(12, 12, 1)

    a.movz(27, 0, 0)       # sum_gamma = 0 (int)
    a.movz(25, 0, 0)       # j = 0
    a.label(".sh_ssvs_j")
    a.cmp(25, 21)
    a.b_cond("ge", ".sh_ssvs_pi")
    a.ldr_x(10, 19, 96)    # q
    a.ldr_d_idx(0, 10, 25)
    # log_odds = log_odds_base + q[j] * d12
    a.fmadd_d(0, 0, 12, 11)
    # prob = 1 / (1 + exp(-log_odds))
    a.fneg_d(0, 0)
    a.bl("fn_exp")
    a.ldr_d_lit(1, 1.0)
    a.fadd_d(0, 0, 1)
    a.fdiv_d(13, 1, 0)     # d13 = prob
    a.mov(0, 23)
    a.bl("rng_uniform")
    a.fcmp_d(0, 13)
    a.b_cond("ge", ".sh_ssvs_zero")
    # gamma[j] = 1.0, psi[j] = tau1^2
    a.ldr_d_lit(0, 1.0)
    a.fmov_d(1, 9)
    a.add_imm(27, 27, 1)
    a.b(".sh_ssvs_store")
    a.label(".sh_ssvs_zero")
    a.ldr_d_lit(0, 0.0)
    a.fmov_d(1, 8)
    a.label(".sh_ssvs_store")
    a.ldr_x(10, 19, 112)   # aux1 = gamma
    a.str_d_idx(0, 10, 25)
    a.ldr_x(10, 19, 104)   # psi
    a.str_d_idx(1, 10, 25)
    a.add_imm(25, 25, 1)
    a.b(".sh_ssvs_j")

    a.label(".sh_ssvs_pi")
    # pi ~ Beta(a_pi + sum_gamma, b_pi + d - sum_gamma)
    a.scvtf_d_x(0, 27)
    a.ldr_d(1, 24, 72)     # a_pi
    a.fadd_d(0, 0, 1)
    a.sub(9, 21, 27)
    a.scvtf_d_x(1, 9)
    a.ldr_d(2, 24, 80)     # b_pi
    a.fadd_d(1, 1, 2)
    a.mov(0, 23)
    a.bl("rng_beta")
    a.ldr_d_lit(1, 1e-4)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 1.0 - 1e-4)
    a.fmin_d(0, 0, 1)
    a.str_d(0, 26, 0)

    a.label(".sh_ret")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9, 10, 11, 12, 13), frame_bytes=FRAME)


def _emit_irf_compute(a: Arm64Asm) -> None:
    """Emit compute_irf_draw: recovers reduced-form B_{1..p}^RF = A^-1 B_{1..p},
    structural impact P = A^-1 Sigma, and propagates Theta_h = sum_{l=1}^{min(p,h)} B_l^RF Theta_{h-l}.

    Signature: compute_irf_draw(x0=theta_slice, x1=h_slice, x2=irf_out, x3=M, x4=p, x5=H, x6=scratch)
      theta_slice: packed [eq0_theta(d0), eq1_theta(d1), ..., eq_{M-1}_theta(d_{M-1})]
      h_slice:     M log-volatilities at date t
      irf_out:     (H+1) * M * M doubles (row-major: h, response i, shock j)
      scratch:     A_mat[M*M] + B_rf[p*M*M]
    """
    FRAME = 64
    a.label("compute_irf_draw")
    a.prologue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9), frame_bytes=FRAME)
    a.mov(19, 0)       # theta_slice
    a.mov(20, 1)       # h_slice
    a.mov(21, 2)       # irf_out
    a.mov(22, 3)       # M
    a.mov(23, 4)       # p
    a.mov(24, 5)       # H
    a.mov(25, 6)       # A_mat[M*M]
    a.mul(26, 22, 22)  # MM = M*M
    a.add(27, 25, 26, lsl=3)  # B_rf[p*M*M]

    # Zero A_mat, B_rf, and irf_out[0..H]
    a.mov(0, 25)
    a.mov(1, 26)
    a.bl("neon_zero_f64")
    a.mov(0, 27)
    a.mul(1, 23, 26)
    a.bl("neon_zero_f64")
    a.mov(0, 21)
    a.add_imm(1, 24, 1)
    a.mul(1, 1, 26)
    a.bl("neon_zero_f64")

    # Fill A_mat (unit lower triangular: A[i,i]=1, A[i,j]=theta_i[k0+j] for j<i)
    # and structural B_struct[l, i, m] = theta_i[1 + l*M + m] directly into B_rf,
    # and Sigma into irf_out[0] = diag(exp(0.5*h[i]))
    a.mul(9, 22, 23)
    a.add_imm(9, 9, 1)         # k0 = 1 + M*p
    a.str_x(9, SP, 0)          # [SP+0] = k0
    a.movz(10, 0, 0)           # offset in theta_slice (in doubles)
    a.str_x(10, SP, 8)
    a.movz(11, 0, 0)           # i = 0
    a.str_x(11, SP, 16)
    a.label(".irf_unpack_i")
    a.ldr_x(11, SP, 16)
    a.cmp(11, 22)
    a.b_cond("ge", ".irf_invA")

    a.ldr_x(10, SP, 8)         # off
    a.add(12, 19, 10, lsl=3)   # eq_ptr = &theta_slice[off]
    # A[i, i] = 1.0
    a.mul(13, 11, 22)
    a.add(14, 13, 11)
    a.ldr_d_lit(0, 1.0)
    a.str_d_idx(0, 25, 14)
    # A[i, j] = eq_ptr[k0 + j] for j = 0..i-1
    a.ldr_x(9, SP, 0)          # k0
    a.movz(14, 0, 0)           # j = 0
    a.label(".irf_A_j")
    a.cmp(14, 11)
    a.b_cond("ge", ".irf_B_copy")
    a.add(15, 9, 14)
    a.ldr_d_idx(0, 12, 15)
    a.add(15, 13, 14)          # i*M + j
    a.str_d_idx(0, 25, 15)
    a.add_imm(14, 14, 1)
    a.b(".irf_A_j")

    # Copy B_struct[l, i, m] = eq_ptr[1 + l*M + m] into B_rf[l*MM + i*M + m]
    a.label(".irf_B_copy")
    a.movz(14, 0, 0)           # l = 0
    a.label(".irf_B_l")
    a.cmp(14, 23)
    a.b_cond("ge", ".irf_sig_i")
    a.mul(15, 14, 26)          # l*MM
    a.add(15, 15, 13)          # l*MM + i*M
    a.movz(16, 0, 0)           # m = 0 (note: x16 is fine outside syscalls!)
    a.label(".irf_B_m")
    a.cmp(16, 22)
    a.b_cond("ge", ".irf_B_l_next")
    a.mul(17, 14, 22)
    a.add_imm(17, 17, 1)
    a.add(17, 17, 16)          # 1 + l*M + m
    a.ldr_d_idx(0, 12, 17)
    a.add(17, 15, 16)
    a.str_d_idx(0, 27, 17)
    a.add_imm(16, 16, 1)
    a.b(".irf_B_m")
    a.label(".irf_B_l_next")
    a.add_imm(14, 14, 1)
    a.b(".irf_B_l")

    # irf_out[0][i, i] = exp(0.5 * h[i])
    a.label(".irf_sig_i")
    a.ldr_d_idx(0, 20, 11)
    a.ldr_d_lit(1, 0.5)
    a.fmul_d(0, 0, 1)
    a.bl("fn_exp")
    a.ldr_x(11, SP, 16)
    a.mul(13, 11, 22)
    a.add(13, 13, 11)
    a.str_d_idx(0, 21, 13)     # Theta_0[i, i] = sigma_i

    # Advance off += k0 + i
    a.ldr_x(9, SP, 0)
    a.ldr_x(10, SP, 8)
    a.add(10, 10, 9)
    a.add(10, 10, 11)
    a.str_x(10, SP, 8)
    a.add_imm(11, 11, 1)
    a.str_x(11, SP, 16)
    a.b(".irf_unpack_i")

    # In-place unit lower-triangular forward solve:
    #   A * X = RHS  =>  for i=0..M-1, for k=0..i-1: X[i, :] -= A[i, k] * X[k, :]
    # Apply to Theta_0 (giving P = A^-1 Sigma) AND to each B_rf[l] (giving B_l^RF = A^-1 B_l)
    a.label(".irf_invA")
    # 1. Solve A * P = Sigma in irf_out[0]
    a.movz(9, 1, 0)            # i = 1..M-1
    a.label(".irf_solveP_i")
    a.cmp(9, 22)
    a.b_cond("ge", ".irf_solveB")
    a.movz(10, 0, 0)           # k = 0..i-1
    a.label(".irf_solveP_k")
    a.cmp(10, 9)
    a.b_cond("ge", ".irf_solveP_i_next")
    a.mul(11, 9, 22)
    a.add(12, 11, 10)
    a.ldr_d_idx(0, 25, 12)     # A[i, k]
    a.mul(13, 10, 22)          # k*M
    a.movz(14, 0, 0)           # col j = 0..M-1
    a.label(".irf_solveP_j")
    a.cmp(14, 22)
    a.b_cond("ge", ".irf_solveP_k_next")
    a.add(15, 11, 14)          # i*M + j
    a.add(16, 13, 14)          # k*M + j
    a.ldr_d_idx(1, 21, 15)
    a.ldr_d_idx(2, 21, 16)
    a.fmsub_d(1, 0, 2, 1)
    a.str_d_idx(1, 21, 15)
    a.add_imm(14, 14, 1)
    a.b(".irf_solveP_j")
    a.label(".irf_solveP_k_next")
    a.add_imm(10, 10, 1)
    a.b(".irf_solveP_k")
    a.label(".irf_solveP_i_next")
    a.add_imm(9, 9, 1)
    a.b(".irf_solveP_i")

    # 2. Solve A * B_l^RF = B_l^struct for l = 0..p-1
    a.label(".irf_solveB")
    a.movz(17, 0, 0)           # l = 0
    a.label(".irf_solveB_l")
    a.cmp(17, 23)
    a.b_cond("ge", ".irf_prop")
    a.mul(15, 17, 26)
    a.add(15, 27, 15, lsl=3)   # x15 = &B_rf[l * MM]
    a.str_x(15, SP, 24)
    a.movz(9, 1, 0)            # i = 1..M-1
    a.label(".irf_sB_i")
    a.cmp(9, 22)
    a.b_cond("ge", ".irf_solveB_l_next")
    a.movz(10, 0, 0)           # k = 0..i-1
    a.label(".irf_sB_k")
    a.cmp(10, 9)
    a.b_cond("ge", ".irf_sB_i_next")
    a.mul(11, 9, 22)
    a.add(12, 11, 10)
    a.ldr_d_idx(0, 25, 12)     # A[i, k]
    a.mul(13, 10, 22)          # k*M
    a.ldr_x(15, SP, 24)        # B_l ptr
    a.movz(14, 0, 0)           # j = 0..M-1
    a.label(".irf_sB_j")
    a.cmp(14, 22)
    a.b_cond("ge", ".irf_sB_k_next")
    a.add(16, 11, 14)          # i*M + j
    a.ldr_d_idx(1, 15, 16)
    a.add(12, 13, 14)          # k*M + j
    a.ldr_d_idx(2, 15, 12)
    a.fmsub_d(1, 0, 2, 1)
    a.str_d_idx(1, 15, 16)
    a.add_imm(14, 14, 1)
    a.b(".irf_sB_j")
    a.label(".irf_sB_k_next")
    a.add_imm(10, 10, 1)
    a.b(".irf_sB_k")
    a.label(".irf_sB_i_next")
    a.add_imm(9, 9, 1)
    a.b(".irf_sB_i")
    a.label(".irf_solveB_l_next")
    a.add_imm(17, 17, 1)
    a.b(".irf_solveB_l")

    # 3. Propagate Theta_h = sum_{l=1}^{min(p, h)} B_rf[l-1] * Theta_{h-l} for h = 1..H
    a.label(".irf_prop")
    a.movz(9, 1, 0)            # h = 1
    a.str_x(9, SP, 24)
    a.label(".irf_h_loop")
    a.ldr_x(9, SP, 24)
    a.cmp(9, 24)
    a.b_cond("gt", ".irf_done")

    # dst = &irf_out[h * MM]
    a.mul(10, 9, 26)
    a.add(10, 21, 10, lsl=3)
    a.str_x(10, SP, 32)

    # l = 1 .. min(p, h)
    a.movz(11, 1, 0)           # l = 1
    a.label(".irf_l_loop")
    a.cmp(11, 23)
    a.b_cond("gt", ".irf_h_next")
    a.cmp(11, 9)
    a.b_cond("gt", ".irf_h_next")

    # B_ptr = &B_rf[(l-1)*MM], prev_ptr = &irf_out[(h-l)*MM]
    a.sub_imm(12, 11, 1)
    a.mul(12, 12, 26)
    a.add(12, 27, 12, lsl=3)   # B_ptr
    a.sub(13, 9, 11)
    a.mul(13, 13, 26)
    a.add(13, 21, 13, lsl=3)   # prev_ptr
    a.ldr_x(10, SP, 32)        # dst_ptr

    # dst[i, j] += sum_k B_ptr[i, k] * prev_ptr[k, j]
    a.movz(14, 0, 0)           # i = 0..M-1
    a.label(".irf_mm_i")
    a.cmp(14, 22)
    a.b_cond("ge", ".irf_l_next")
    a.movz(15, 0, 0)           # j = 0..M-1
    a.label(".irf_mm_j")
    a.cmp(15, 22)
    a.b_cond("ge", ".irf_mm_i_next")
    a.mul(16, 14, 22)
    a.add(16, 16, 15)          # i*M + j
    a.ldr_d_idx(0, 10, 16)     # acc = dst[i, j]
    a.movz(17, 0, 0)           # k = 0..M-1
    a.label(".irf_mm_k")
    a.cmp(17, 22)
    a.b_cond("ge", ".irf_mm_j_store")
    a.mul(1, 14, 22)
    a.add(1, 1, 17)            # i*M + k
    a.ldr_d_idx(1, 12, 1)      # B[i, k]
    a.mul(2, 17, 22)
    a.add(2, 2, 15)            # k*M + j
    a.ldr_d_idx(2, 13, 2)      # prev[k, j]
    a.fmadd_d(0, 1, 2, 0)
    a.add_imm(17, 17, 1)
    a.b(".irf_mm_k")
    a.label(".irf_mm_j_store")
    a.str_d_idx(0, 10, 16)
    a.add_imm(15, 15, 1)
    a.b(".irf_mm_j")
    a.label(".irf_mm_i_next")
    a.add_imm(14, 14, 1)
    a.b(".irf_mm_i")

    a.label(".irf_l_next")
    a.add_imm(11, 11, 1)
    a.b(".irf_l_loop")

    a.label(".irf_h_next")
    a.add_imm(9, 9, 1)
    a.str_x(9, SP, 24)
    a.b(".irf_h_loop")

    a.label(".irf_done")
    a.epilogue(saved_x=(19, 20, 21, 22, 23, 24, 25, 26, 27), saved_d=(8, 9), frame_bytes=FRAME)


def _emit_op_tvpvar_fit(a: Arm64Asm) -> None:
    """Op 4: Complete Chan-Eisenstat (2018) / Del Negro-Primiceri (2015) / shrinkTVPVAR
    TVP-VAR-SV Gibbs sampler with IG/Horseshoe/Triple-Gamma/SSVS ASIS shrinkage,
    Omori10/KSC7 SV, time-varying IRFs, and DIC/WAIC pointwise log-likelihoods.
    """
    # FitState struct in x28 (allocated via mmap, 1024 bytes):
    # Header ints (0..87):
    FS_TEFF = 0
    FS_M = 8
    FS_P = 16
    FS_NDRAWS = 24
    FS_BURN = 32
    FS_THIN = 40
    FS_SHRINK = 48
    FS_SVMIX = 56
    FS_IRF_H = 64
    FS_NIRF = 72
    FS_SEED = 80
    # Hyperparameters (16 f64 = 128 bytes at 88..215)
    FS_HYPER = 88
    # Derived sizes (216..263)
    FS_K0 = 216          # 1 + M*p
    FS_DTOT = 224        # sum_{i=0}^{M-1} (k0 + i)
    FS_DMAX = 232        # k0 + M - 1
    FS_OUT_BYTES = 240
    FS_TOTAL_ITERS = 248 # burn + n_draws * thin
    # Input pointers (256..287)
    FS_IRF_DATES = 256
    FS_Y_OBS = 264
    FS_X_LAGS = 272
    FS_MU0_FLAT = 280
    # Output pointers (288..399)
    FS_OUT_BASE = 288
    FS_THETA_MEAN = 296
    FS_THETA_VAR = 304
    FS_THETA0_MEAN = 312
    FS_Q_MEAN = 320
    FS_Q_DRAWS = 328
    FS_GAMMA_MEAN = 336
    FS_H_MEAN = 344
    FS_H_VAR = 352
    FS_S2ETA_DRAWS = 360
    FS_LL_DRAWS = 368
    FS_PW_LL_MEAN = 376
    FS_PW_LL_VAR = 384
    FS_PW_LPPD = 392
    FS_IRF_DRAWS = 400
    # Aux & equation workspace pointers (408..639)
    FS_LL_MAT = 408          # n_draws * T_eff
    FS_IRF_THETA = 416       # n_draws * n_irf * D_tot
    FS_IRF_HBUF = 424        # n_draws * n_irf * M
    FS_IRF_SCRATCH = 432     # (p + 1) * M * M
    FS_RNG = 440             # 48 bytes (440..487)
    FS_SV_STATE = 488        # 56 bytes (488..543)
    FS_GLOB1 = 544           # 8 bytes (tau2 / phi / pi)
    FS_GLOB2 = 552           # 8 bytes (xi)
    # Per-equation workspace pointers (560..719)
    FS_WS_X = 560
    FS_WS_Y = 568
    FS_WS_U = 576
    FS_WS_H = 584
    FS_WS_THETA = 592
    FS_WS_THETA0 = 600
    FS_WS_OMEGA = 608
    FS_WS_Q = 616
    FS_WS_PSI = 624
    FS_WS_AUX1 = 632
    FS_WS_AUX2 = 640
    FS_WS_D = 648
    FS_WS_E = 656
    FS_WS_B = 664
    FS_WS_LDIAG = 672
    FS_WS_LSUB = 680
    FS_WS_TMPDD = 688
    FS_WS_V = 696
    FS_WS_SVSCR = 704
    FS_WS_NCPP = 712
    FS_WS_NCPL = 720
    FS_WS_NCPR = 728
    FS_WS_NCPV = 736
    FS_WS_NCPA = 744
    FS_WS_NCPZ = 752
    # EqCtx struct for update_eq_params (192 bytes at 768..959)
    FS_EQCTX = 768
    # Loop state (960..1023)
    FS_EQ_I = 960
    FS_EQ_D = 968
    FS_EQ_DOFF = 976       # cumulative sum_{m<i} d_m
    FS_EQ_TDOFF = 984      # T_eff * eq_doff
    FS_ITER = 992
    FS_KEPT = 1000

    a.label("op_tvpvar_fit")
    # Allocate 1024-byte FitState struct via mmap (page-aligned, zero-initialized)
    a.mov_imm64(0, 4096)
    a.bl("sys_mmap")
    a.mov(28, 0)           # x28 = FitState ptr (preserved globally!)

    # Read 88-byte int header + 128-byte hyper block = 216 bytes into FitState[0..215]
    a.mov(0, 28)
    a.movz(1, 216, 0)
    a.bl("read_all")

    # Seed RNG at FitState + FS_RNG
    a.add_imm(0, 28, FS_RNG)
    a.ldr_x(1, 28, FS_SEED)
    a.bl("rng_seed")

    # Compute derived sizes:
    #   k0 = 1 + M*p
    #   d_max = k0 + M - 1
    #   D_tot = M*k0 + M*(M-1)/2
    #   total_iters = burn + n_draws * thin
    a.ldr_x(19, 28, FS_TEFF)
    a.ldr_x(20, 28, FS_M)
    a.ldr_x(21, 28, FS_P)
    a.ldr_x(22, 28, FS_NDRAWS)
    a.mul(9, 20, 21)
    a.add_imm(9, 9, 1)
    a.str_x(9, 28, FS_K0)          # k0
    a.add(10, 9, 20)
    a.sub_imm(10, 10, 1)
    a.str_x(10, 28, FS_DMAX)       # d_max
    a.mul(11, 20, 9)               # M*k0
    a.sub_imm(12, 20, 1)
    a.mul(12, 20, 12)
    a.lsr_imm(12, 12, 1)           # M*(M-1)/2
    a.add(11, 11, 12)
    a.str_x(11, 28, FS_DTOT)       # D_tot
    a.ldr_x(13, 28, FS_BURN)
    a.ldr_x(14, 28, FS_THIN)
    a.madd(13, 22, 14, 13)
    a.str_x(13, 28, FS_TOTAL_ITERS)

    # Compute total arena size (in doubles/8-byte words) and mmap once:
    # Input words: n_irf + T_eff*M + T_eff*k0 + D_tot
    a.ldr_x(23, 28, FS_NIRF)
    a.ldr_x(24, 28, FS_IRF_H)
    a.mov(25, 23)                  # running word count
    a.madd(25, 19, 20, 25)         # + T_eff*M
    a.madd(25, 19, 9, 25)          # + T_eff*k0
    a.add(25, 25, 11)              # + D_tot

    # Output words:
    #   2*T_eff*D_tot + 3*D_tot + n_draws*D_tot + 2*M*T_eff + n_draws*M + n_draws + 3*T_eff
    #   + n_draws*n_irf*(H+1)*M*M
    a.mul(12, 19, 11)              # T_eff * D_tot
    a.lsl_imm(26, 12, 1)           # 2*T_eff*D_tot
    a.add(26, 26, 11)
    a.add(26, 26, 11, lsl=1)       # + 3*D_tot
    a.madd(26, 22, 11, 26)         # + n_draws*D_tot
    a.mul(13, 20, 19)              # M*T_eff
    a.add(26, 26, 13, lsl=1)       # + 2*M*T_eff
    a.madd(26, 22, 20, 26)         # + n_draws*M
    a.add(26, 26, 22)              # + n_draws
    a.add(26, 26, 19)
    a.add(26, 26, 19, lsl=1)       # + 3*T_eff
    a.add_imm(14, 24, 1)           # H+1
    a.mul(14, 14, 20)
    a.mul(14, 14, 20)              # (H+1)*M*M
    a.mul(14, 14, 23)              # n_irf*(H+1)*M*M
    a.madd(26, 22, 14, 26)         # + n_draws*n_irf*(H+1)*M*M
    a.lsl_imm(15, 26, 3)
    a.str_x(15, 28, FS_OUT_BYTES)
    a.add(25, 25, 26)

    # Aux words: ll_mat[n_draws*T_eff] + irf_theta[n_draws*n_irf*D_tot] + irf_h[n_draws*n_irf*M] + irf_scr[(p+1)*M*M]
    a.madd(25, 22, 19, 25)         # ll_mat
    a.mul(14, 22, 23)              # n_draws*n_irf
    a.madd(25, 14, 11, 25)         # irf_theta
    a.madd(25, 14, 20, 25)         # irf_h
    a.add_imm(15, 21, 1)
    a.mul(15, 15, 20)
    a.madd(25, 15, 20, 25)         # irf_scratch

    # Equation workspace words (d_max = x10):
    #   4*T*d_max^2 + 4*T*d_max + 9*T + 9*d_max^2 + 16*d_max + 64 (generous upper bound)
    a.mul(12, 10, 10)              # d_max^2
    a.mul(13, 19, 12)              # T*d_max^2
    a.add(25, 25, 13, lsl=2)       # 4*T*d_max^2 (D, E, Ldiag, Lsub)
    a.mul(13, 19, 10)              # T*d_max
    a.add(25, 25, 13, lsl=2)       # 4*T*d_max (X, theta, b, v)
    a.movz(14, 10, 0)
    a.madd(25, 19, 14, 25)         # 10*T (y, u, h, sv_scratch[6T])
    a.movz(14, 10, 0)
    a.madd(25, 12, 14, 25)         # 10*d_max^2 (tmp_dd, ncp_P[4], ncp_L[4])
    a.movz(14, 20, 0)
    a.madd(25, 10, 14, 25)         # 20*d_max (theta0, omega, q, psi, aux1, aux2, ncp_r/v/a/z[8])
    a.add_imm(25, 25, 256)

    a.lsl_imm(0, 25, 3)
    a.add_imm(0, 0, 4096)
    a.bl("sys_mmap")
    a.mov(25, 0)                   # x25 = bump cursor through zeroed arena

    def alloc_words(fs_off: int, words_reg: int) -> None:
        a.str_x(25, 28, fs_off)
        a.add(25, 25, words_reg, lsl=3)

    # Carve inputs (contiguous for one read_all!)
    a.ldr_x(9, 28, FS_K0)
    a.ldr_x(10, 28, FS_DMAX)
    a.ldr_x(11, 28, FS_DTOT)
    a.mov(26, 25)                  # input start
    alloc_words(FS_IRF_DATES, 23)
    a.mul(12, 19, 20)
    alloc_words(FS_Y_OBS, 12)
    a.mul(12, 19, 9)
    alloc_words(FS_X_LAGS, 12)
    alloc_words(FS_MU0_FLAT, 11)
    # Read entire input payload in one shot!
    a.sub(1, 25, 26)
    a.mov(0, 26)
    a.bl("read_all")

    # Carve outputs (contiguous from FS_OUT_BASE, already zeroed by mmap!)
    a.str_x(25, 28, FS_OUT_BASE)
    a.mul(12, 19, 11)              # T_eff * D_tot
    alloc_words(FS_THETA_MEAN, 12)
    alloc_words(FS_THETA_VAR, 12)
    alloc_words(FS_THETA0_MEAN, 11)
    alloc_words(FS_Q_MEAN, 11)
    a.mul(12, 22, 11)
    alloc_words(FS_Q_DRAWS, 12)
    alloc_words(FS_GAMMA_MEAN, 11)
    a.mul(12, 20, 19)
    alloc_words(FS_H_MEAN, 12)
    alloc_words(FS_H_VAR, 12)
    a.mul(12, 22, 20)
    alloc_words(FS_S2ETA_DRAWS, 12)
    alloc_words(FS_LL_DRAWS, 22)
    alloc_words(FS_PW_LL_MEAN, 19)
    alloc_words(FS_PW_LL_VAR, 19)
    alloc_words(FS_PW_LPPD, 19)
    a.add_imm(12, 24, 1)
    a.mul(12, 12, 20)
    a.mul(12, 12, 20)
    a.mul(12, 12, 23)
    a.mul(12, 12, 22)
    alloc_words(FS_IRF_DRAWS, 12)

    # Carve aux buffers
    a.mul(12, 22, 19)
    alloc_words(FS_LL_MAT, 12)
    a.mul(12, 22, 23)
    a.mul(13, 12, 11)
    alloc_words(FS_IRF_THETA, 13)
    a.mul(13, 12, 20)
    alloc_words(FS_IRF_HBUF, 13)
    a.add_imm(12, 21, 1)
    a.mul(12, 12, 20)
    a.mul(12, 12, 20)
    alloc_words(FS_IRF_SCRATCH, 12)

    # Carve reusable equation workspace (sized for d_max = x10)
    a.mul(12, 19, 10)              # T*d_max
    a.mul(13, 10, 10)              # d_max^2
    a.mul(14, 19, 13)              # T*d_max^2
    a.lsl_imm(15, 10, 1)           # 2*d_max
    a.lsl_imm(16, 13, 2)           # 4*d_max^2
    alloc_words(FS_WS_X, 12)
    alloc_words(FS_WS_Y, 19)
    alloc_words(FS_WS_U, 19)
    alloc_words(FS_WS_H, 19)
    alloc_words(FS_WS_THETA, 12)
    alloc_words(FS_WS_THETA0, 10)
    alloc_words(FS_WS_OMEGA, 10)
    alloc_words(FS_WS_Q, 10)
    alloc_words(FS_WS_PSI, 10)
    alloc_words(FS_WS_AUX1, 10)
    alloc_words(FS_WS_AUX2, 10)
    alloc_words(FS_WS_D, 14)
    alloc_words(FS_WS_E, 14)
    alloc_words(FS_WS_B, 12)
    alloc_words(FS_WS_LDIAG, 14)
    alloc_words(FS_WS_LSUB, 14)
    alloc_words(FS_WS_TMPDD, 13)
    alloc_words(FS_WS_V, 12)
    a.movz(17, 6, 0)
    a.mul(17, 17, 19)
    alloc_words(FS_WS_SVSCR, 17)
    alloc_words(FS_WS_NCPP, 16)
    alloc_words(FS_WS_NCPL, 16)
    alloc_words(FS_WS_NCPR, 15)
    alloc_words(FS_WS_NCPV, 15)
    alloc_words(FS_WS_NCPA, 15)
    alloc_words(FS_WS_NCPZ, 15)

    # Pre-populate static fields of EqCtx at FitState + FS_EQCTX
    a.add_imm(9, 28, FS_EQCTX)
    a.str_x(19, 9, 0)              # T_eff
    a.ldr_x(10, 28, FS_SHRINK)
    a.str_x(10, 9, 16)             # shrinkage_mode
    a.add_imm(10, 28, FS_RNG)
    a.str_x(10, 9, 24)             # rng_ptr
    a.add_imm(10, 28, FS_HYPER)
    a.str_x(10, 9, 32)             # hyper_ptr
    for ctx_off, fs_off in (
        (40, FS_WS_X), (48, FS_WS_Y), (56, FS_WS_H), (64, FS_WS_THETA),
        (72, FS_WS_THETA0), (88, FS_WS_OMEGA), (96, FS_WS_Q), (104, FS_WS_PSI),
        (112, FS_WS_AUX1), (120, FS_WS_AUX2), (144, FS_WS_NCPP), (152, FS_WS_NCPL),
        (160, FS_WS_NCPR), (168, FS_WS_NCPV), (176, FS_WS_NCPA), (184, FS_WS_NCPZ),
    ):
        a.ldr_x(10, 28, fs_off)
        a.str_x(10, 9, ctx_off)
    a.add_imm(10, 28, FS_GLOB1)
    a.str_x(10, 9, 128)
    a.add_imm(10, 28, FS_GLOB2)
    a.str_x(10, 9, 136)

    # ---------------- Equation Loop: i = 0 .. M-1 ----------------
    a.movz(9, 0, 0)
    a.str_x(9, 28, FS_EQ_I)
    a.str_x(9, 28, FS_EQ_DOFF)
    a.str_x(9, 28, FS_EQ_TDOFF)

    a.label(".fit_eq_loop")
    a.ldr_x(19, 28, FS_EQ_I)       # i
    a.ldr_x(20, 28, FS_M)
    a.cmp(19, 20)
    a.b_cond("ge", ".fit_post_all")

    # d_i = k0 + i
    a.ldr_x(21, 28, FS_K0)
    a.add(22, 21, 19)              # x22 = d_i
    a.str_x(22, 28, FS_EQ_D)
    a.add_imm(9, 28, FS_EQCTX)
    a.str_x(22, 9, 8)              # EqCtx.d = d_i
    a.ldr_x(10, 28, FS_MU0_FLAT)
    a.ldr_x(11, 28, FS_EQ_DOFF)
    a.add(10, 10, 11, lsl=3)
    a.str_x(10, 9, 80)             # EqCtx.mu0 = &mu0_flat[doff]

    # Build X_i[T_eff * d_i] and y_i[T_eff]
    a.ldr_x(23, 28, FS_TEFF)
    a.ldr_x(24, 28, FS_Y_OBS)
    a.ldr_x(25, 28, FS_X_LAGS)
    a.ldr_x(26, 28, FS_WS_X)
    a.ldr_x(27, 28, FS_WS_Y)
    a.movz(9, 0, 0)                # t = 0
    a.label(".fit_build_t")
    a.cmp(9, 23)
    a.b_cond("ge", ".fit_init_eq")
    # y_i[t] = Y_obs[t*M + i]
    a.mul(10, 9, 20)
    a.add(11, 10, 19)
    a.ldr_d_idx(0, 24, 11)
    a.str_d_idx(0, 27, 9)
    # X_i[t, 0..k0-1] = X_lags[t, 0..k0-1]
    a.mul(12, 9, 22)               # t * d_i
    a.mul(13, 9, 21)               # t * k0
    a.movz(14, 0, 0)               # c = 0
    a.label(".fit_build_lag")
    a.cmp(14, 21)
    a.b_cond("ge", ".fit_build_contemp")
    a.add(15, 13, 14)
    a.ldr_d_idx(0, 25, 15)
    a.add(15, 12, 14)
    a.str_d_idx(0, 26, 15)
    a.add_imm(14, 14, 1)
    a.b(".fit_build_lag")
    # X_i[t, k0 + j] = -Y_obs[t*M + j] for j = 0..i-1
    a.label(".fit_build_contemp")
    a.movz(14, 0, 0)
    a.label(".fit_build_cj")
    a.cmp(14, 19)
    a.b_cond("ge", ".fit_build_t_next")
    a.add(15, 10, 14)
    a.ldr_d_idx(0, 24, 15)
    a.fneg_d(0, 0)
    a.add(15, 12, 21)
    a.add(15, 15, 14)
    a.str_d_idx(0, 26, 15)
    a.add_imm(14, 14, 1)
    a.b(".fit_build_cj")
    a.label(".fit_build_t_next")
    a.add_imm(9, 9, 1)
    a.b(".fit_build_t")

    # Initialize equation i states: theta0=mu0, theta[t,:]=mu0, omega=0.05, q=0.0025, psi=0.01, aux1=1, aux2=1
    a.label(".fit_init_eq")
    a.ldr_x(9, 28, FS_EQCTX + 80)  # mu0_i
    a.ldr_x(10, 28, FS_WS_THETA0)
    a.ldr_x(11, 28, FS_WS_OMEGA)
    a.ldr_x(12, 28, FS_WS_Q)
    a.ldr_x(13, 28, FS_WS_PSI)
    a.ldr_x(14, 28, FS_WS_AUX1)
    a.ldr_x(15, 28, FS_WS_AUX2)
    a.ldr_d_lit(1, 0.05)
    a.ldr_d_lit(2, 0.0025)
    a.ldr_d_lit(3, 0.01)
    a.ldr_d_lit(4, 1.0)
    a.movz(16, 0, 0)
    a.label(".fit_init_j")
    a.cmp(16, 22)
    a.b_cond("ge", ".fit_init_glob")
    a.ldr_d_idx(0, 9, 16)
    a.str_d_idx(0, 10, 16)
    a.str_d_idx(1, 11, 16)
    a.str_d_idx(2, 12, 16)
    a.str_d_idx(3, 13, 16)
    a.str_d_idx(4, 14, 16)
    a.str_d_idx(4, 15, 16)
    a.add_imm(16, 16, 1)
    a.b(".fit_init_j")

    # Initialize glob1/glob2 depending on shrinkage_mode
    a.label(".fit_init_glob")
    a.ldr_x(16, 28, FS_SHRINK)
    a.cmp_imm(16, SHRINKAGE_HORSESHOE)
    a.b_cond("ne", ".fit_init_g_not_hs")
    a.ldr_d_lit(0, 0.01)           # tau2 = 0.01
    a.str_d(0, 28, FS_GLOB1)
    a.ldr_d_lit(0, 1.0)            # xi = 1.0
    a.str_d(0, 28, FS_GLOB2)
    a.b(".fit_init_sv")
    a.label(".fit_init_g_not_hs")
    a.cmp_imm(16, SHRINKAGE_TRIPLE_GAMMA)
    a.b_cond("ne", ".fit_init_g_ssvs")
    a.ldr_d_lit(0, 1.0)            # phi = 1.0
    a.str_d(0, 28, FS_GLOB1)
    a.b(".fit_init_sv")
    a.label(".fit_init_g_ssvs")
    a.ldr_d_lit(0, 0.5)            # pi = 0.5
    a.str_d(0, 28, FS_GLOB1)

    # Initialize theta[t,:] = mu0 and h[t] = sv_mu_h0, plus sv_state
    a.label(".fit_init_sv")
    a.ldr_d(0, 28, FS_HYPER + 104) # sv_mu_h0
    a.str_d(0, 28, FS_SV_STATE + 0)
    a.ldr_d_lit(1, 0.05)
    a.str_d(1, 28, FS_SV_STATE + 8)
    a.str_d(0, 28, FS_SV_STATE + 16)
    a.ldr_d(1, 28, FS_HYPER + 112) # sv_v_h0
    a.str_d(1, 28, FS_SV_STATE + 24)
    a.ldr_d(1, 28, FS_HYPER + 88)  # sv_a_eta
    a.str_d(1, 28, FS_SV_STATE + 32)
    a.ldr_d(1, 28, FS_HYPER + 96)  # sv_b_eta
    a.str_d(1, 28, FS_SV_STATE + 40)
    a.ldr_d(1, 28, FS_HYPER + 120) # sv_offset
    a.str_d(1, 28, FS_SV_STATE + 48)

    a.ldr_x(24, 28, FS_WS_H)
    a.ldr_x(25, 28, FS_WS_THETA)
    a.ldr_x(26, 28, FS_EQCTX + 80) # mu0_i
    a.movz(9, 0, 0)                # t = 0
    a.label(".fit_init_th")
    a.cmp(9, 23)
    a.b_cond("ge", ".fit_gibbs_start")
    a.str_d_idx(0, 24, 9)          # h[t] = sv_mu_h0
    a.mul(10, 9, 22)
    a.movz(11, 0, 0)
    a.label(".fit_init_thj")
    a.cmp(11, 22)
    a.b_cond("ge", ".fit_init_th_next")
    a.ldr_d_idx(1, 26, 11)
    a.add(12, 10, 11)
    a.str_d_idx(1, 25, 12)
    a.add_imm(11, 11, 1)
    a.b(".fit_init_thj")
    a.label(".fit_init_th_next")
    a.add_imm(9, 9, 1)
    a.b(".fit_init_th")

    # ---------------- Gibbs Loop for Equation i ----------------
    a.label(".fit_gibbs_start")
    a.movz(9, 0, 0)
    a.str_x(9, 28, FS_ITER)
    a.str_x(9, 28, FS_KEPT)

    a.label(".fit_gibbs_loop")
    a.ldr_x(19, 28, FS_ITER)
    a.ldr_x(20, 28, FS_TOTAL_ITERS)
    a.cmp(19, 20)
    a.b_cond("ge", ".fit_eq_finish")

    # === Gibbs Step 1: Assemble block-tridiagonal D[T*d^2], E[(T-1)*d^2], b[T*d] & sample theta_{1:T} ===
    a.ldr_x(23, 28, FS_TEFF)       # T
    a.ldr_x(22, 28, FS_EQ_D)       # d
    a.mul(24, 22, 22)  # dd = d*d

    # Specialize the rank-one measurement update. Only diagonal E is
    # consumed by rw_factor. Cache inverse variances across all dates.
    for d in _SMALL:
        a.cmp_imm(22, d)
        a.b_cond("ne", f".asm_skip_{d}")
        a.ldr_x(0, 28, FS_WS_X)
        a.ldr_x(1, 28, FS_WS_Y)
        a.ldr_x(2, 28, FS_WS_D)
        a.ldr_x(3, 28, FS_WS_E)
        a.ldr_x(4, 28, FS_WS_B)
        a.ldr_x(5, 28, FS_WS_H)
        a.ldr_x(6, 28, FS_WS_Q)
        a.ldr_x(7, 28, FS_WS_THETA0)
        a.ldr_d_lit(0, 1.0)
        for j in range(d):
            a.ldr_d(1, 6, j * 8)
            a.fdiv_d(16 + j, 0, 1)
            a.fneg_d(22 + j, 16 + j)
        a.movz(25, 0, 0)
        a.sub_imm(26, 23, 1)
        a.label(f".asm_fast_{d}")
        a.ldr_d_idx(0, 5, 25)
        a.fneg_d(0, 0)
        a.bl("fn_exp")
        a.ldr_d_idx(1, 1, 25)
        a.fmul_d(1, 1, 0)
        a.cmp(25, 26)
        for i in range(d):
            a.ldr_d(2, 0, i * 8)
            a.fmul_d(3, 0, 2)
            a.fmul_d(4, 1, 2)
            a.str_d(4, 4, i * 8)
            for j in range(i):
                a.ldr_d(4, 0, j * 8)
                a.fmul_d(4, 3, 4)
                a.str_d(4, 2, (i * d + j) * 8)
            a.fmul_d(3, 3, 2)
            a.fadd_d(4, 16 + i, 16 + i)
            a.fcsel_d(4, 16 + i, 4, "eq")
            a.fadd_d(3, 3, 4)
            a.str_d(3, 2, (i * d + i) * 8)
        a.b_cond("eq", f".asm_end_{d}")
        for j in range(d):
            a.str_d(22 + j, 3, (j * d + j) * 8)
        a.add_imm(0, 0, 8 * d)
        a.add_imm(2, 2, 8 * d * d)
        a.add_imm(3, 3, 8 * d * d)
        a.add_imm(4, 4, 8 * d)
        a.add_imm(25, 25, 1)
        a.b(f".asm_fast_{d}")
        a.label(f".asm_end_{d}")
        a.ldr_x(4, 28, FS_WS_B)
        for j in range(d):
            a.ldr_d(0, 7, j * 8)
            a.ldr_d(1, 4, j * 8)
            a.fmadd_d(1, 16 + j, 0, 1)
            a.str_d(1, 4, j * 8)
        a.b(".fit_band_sample")
        a.label(f".asm_skip_{d}")

    # Zero D, E, b
    a.ldr_x(0, 28, FS_WS_D)
    a.mul(1, 23, 24)
    a.bl("neon_zero_f64")
    a.ldr_x(0, 28, FS_WS_E)
    a.sub_imm(1, 23, 1)
    a.mul(1, 1, 24)
    a.bl("neon_zero_f64")
    a.ldr_x(0, 28, FS_WS_B)
    a.mul(1, 23, 22)
    a.bl("neon_zero_f64")

    # Fill prior precision & likelihood precision across t = 0..T-1
    a.movz(25, 0, 0)               # t = 0
    a.label(".fit_asm_t")
    a.cmp(25, 23)
    a.b_cond("ge", ".fit_band_sample")

    # w_t = exp(-h[t])
    a.ldr_x(9, 28, FS_WS_H)
    a.ldr_d_idx(0, 9, 25)
    a.fneg_d(0, 0)
    a.bl("fn_exp")
    a.fmov_d(8, 0)                 # d8 = w_t

    # D[t] += w_t * x_t * x_t^T (real NEON outer_add!)
    a.mul(9, 25, 24)               # t * dd
    a.ldr_x(10, 28, FS_WS_D)
    a.add(0, 10, 9, lsl=3)         # &D[t]
    a.mul(11, 25, 22)              # t * d
    a.ldr_x(12, 28, FS_WS_X)
    a.add(1, 12, 11, lsl=3)        # &X[t]
    a.fmov_d(0, 8)
    a.mov(2, 22)
    a.bl("neon_outer_add_fast")

    # b[t] += (w_t * y[t]) * x_t (real NEON axpy_add!)
    a.ldr_x(9, 28, FS_WS_Y)
    a.ldr_d_idx(0, 9, 25)
    a.fmul_d(0, 0, 8)
    a.mul(11, 25, 22)
    a.ldr_x(10, 28, FS_WS_B)
    a.add(0, 10, 11, lsl=3)        # &b[t]
    a.ldr_x(12, 28, FS_WS_X)
    a.add(1, 12, 11, lsl=3)        # &X[t]
    a.mov(2, 22)
    a.bl("neon_axpy_add")

    # Add diagonal prior Q^-1 to D[t], -Q^-1 to E[t] (if t < T-1), and Q^-1*theta0 to b[0] (if t == 0)
    a.mul(9, 25, 24)               # t * dd
    a.ldr_x(10, 28, FS_WS_D)
    a.add(10, 10, 9, lsl=3)        # D_t
    a.ldr_x(11, 28, FS_WS_E)
    a.add(11, 11, 9, lsl=3)        # E_t
    a.ldr_x(12, 28, FS_WS_Q)       # q[d]
    a.sub_imm(13, 23, 1)           # T - 1
    a.movz(14, 0, 0)               # j = 0
    a.label(".fit_prior_j")
    a.cmp(14, 22)
    a.b_cond("ge", ".fit_asm_t_next")
    a.ldr_d_idx(0, 12, 14)         # q[j]
    a.ldr_d_lit(1, 1e-12)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)              # inv_q = 1 / q[j]
    a.mul(15, 14, 22)
    a.add(15, 15, 14)              # j*d + j
    a.ldr_d_idx(2, 10, 15)         # D_t[j, j]
    a.cmp(25, 13)
    a.b_cond("eq", ".fit_prior_last")
    # t < T-1: D_t[j,j] += 2*inv_q, E_t[j,j] = -inv_q
    a.fadd_d(3, 0, 0)
    a.fadd_d(2, 2, 3)
    a.str_d_idx(2, 10, 15)
    a.fneg_d(3, 0)
    a.str_d_idx(3, 11, 15)
    a.b(".fit_prior_b0")
    a.label(".fit_prior_last")
    a.fadd_d(2, 2, 0)
    a.str_d_idx(2, 10, 15)
    a.label(".fit_prior_b0")
    a.cbnz(25, ".fit_prior_j_next")
    # t == 0: b[0, j] += inv_q * theta0[j]
    a.ldr_x(16, 28, FS_WS_B)
    a.ldr_x(17, 28, FS_WS_THETA0)
    a.ldr_d_idx(2, 16, 14)
    a.ldr_d_idx(3, 17, 14)
    a.fmadd_d(2, 0, 3, 2)
    a.str_d_idx(2, 16, 14)
    a.label(".fit_prior_j_next")
    a.add_imm(14, 14, 1)
    a.b(".fit_prior_j")

    a.label(".fit_asm_t_next")
    a.add_imm(25, 25, 1)
    a.b(".fit_asm_t")

    # Band-Cholesky factor + forward solve + sample theta_{1:T}!
    a.label(".fit_band_sample")
    a.ldr_x(0, 28, FS_WS_D)
    a.ldr_x(1, 28, FS_WS_E)
    a.ldr_x(2, 28, FS_WS_LDIAG)
    a.ldr_x(3, 28, FS_WS_LSUB)
    a.mov(4, 23)
    a.mov(5, 22)
    a.ldr_x(6, 28, FS_WS_TMPDD)
    a.bl("rw_factor")

    a.ldr_x(0, 28, FS_WS_LDIAG)
    a.ldr_x(1, 28, FS_WS_LSUB)
    a.ldr_x(2, 28, FS_WS_B)
    a.ldr_x(3, 28, FS_WS_V)
    a.mov(4, 23)
    a.mov(5, 22)
    a.bl("band_forward_solve")

    a.ldr_x(0, 28, FS_WS_LDIAG)
    a.ldr_x(1, 28, FS_WS_LSUB)
    a.ldr_x(2, 28, FS_WS_V)
    a.ldr_x(3, 28, FS_WS_THETA)
    a.mov(4, 23)
    a.mov(5, 22)
    a.add_imm(6, 28, FS_RNG)
    a.bl("band_draw_from_v")

    # === Gibbs Step 2: Shrinkage & ASIS update (theta0, omega, q, psi, hyperparams) ===
    a.add_imm(0, 28, FS_EQCTX)
    a.bl("update_eq_params")

    # === Gibbs Step 3: Compute orthogonalized residuals u_i[t] = y_i[t] - dot(X_i[t], theta[t]) ===
    a.ldr_x(23, 28, FS_TEFF)
    a.ldr_x(22, 28, FS_EQ_D)
    a.ldr_x(24, 28, FS_WS_X)
    a.ldr_x(25, 28, FS_WS_THETA)
    a.ldr_x(26, 28, FS_WS_Y)
    a.ldr_x(27, 28, FS_WS_U)
    a.movz(19, 0, 0)               # t = 0
    a.label(".fit_res_t")
    a.cmp(19, 23)
    a.b_cond("ge", ".fit_sv_step")
    a.mul(9, 19, 22)
    a.add(0, 24, 9, lsl=3)
    a.add(1, 25, 9, lsl=3)
    a.mov(2, 22)
    a.bl("neon_dot")
    a.ldr_d_idx(1, 26, 19)
    a.fsub_d(1, 1, 0)
    a.str_d_idx(1, 27, 19)
    a.add_imm(19, 19, 1)
    a.b(".fit_res_t")

    # === Gibbs Step 4: Del Negro-Primiceri Omori10/KSC7 SV smoother ===
    a.label(".fit_sv_step")
    a.ldr_x(0, 28, FS_WS_U)
    a.ldr_x(1, 28, FS_WS_H)
    a.mov(2, 23)
    a.ldr_x(3, 28, FS_SVMIX)
    a.add_imm(4, 28, FS_RNG)
    a.add_imm(5, 28, FS_SV_STATE)
    a.movz(7, 0, 0)  # residuals change in each Gibbs sweep
    a.ldr_x(6, 28, FS_WS_SVSCR)
    a.bl("sv_omori_step")

    # === Check if this draw is kept: iter >= burn and (iter - burn) % thin == 0 ===
    a.ldr_x(19, 28, FS_ITER)
    a.ldr_x(20, 28, FS_BURN)
    a.cmp(19, 20)
    a.b_cond("lt", ".fit_iter_next")
    a.sub(9, 19, 20)               # post_idx = iter - burn
    a.ldr_x(10, 28, FS_THIN)
    a.udiv(11, 9, 10)
    a.msub(12, 11, 10, 9)          # rem = post_idx % thin
    a.cbnz(12, ".fit_iter_next")
    # x11 = kept draw index s!
    a.str_x(11, 28, FS_KEPT)

    # Accumulate theta_mean, theta_var (T*d_i elements)
    a.ldr_x(22, 28, FS_EQ_D)
    a.ldr_x(23, 28, FS_TEFF)
    a.mul(24, 23, 22)              # T*d_i
    a.ldr_x(25, 28, FS_EQ_TDOFF)
    a.ldr_x(9, 28, FS_THETA_MEAN)
    a.add(9, 9, 25, lsl=3)
    a.ldr_x(10, 28, FS_THETA_VAR)
    a.add(10, 10, 25, lsl=3)
    a.ldr_x(11, 28, FS_WS_THETA)
    a.movz(12, 0, 0)
    a.label(".fit_acc_th")
    a.cmp(12, 24)
    a.b_cond("ge", ".fit_acc_params")
    a.ldr_d_idx(0, 11, 12)
    a.ldr_d_idx(1, 9, 12)
    a.fadd_d(1, 1, 0)
    a.str_d_idx(1, 9, 12)
    a.ldr_d_idx(2, 10, 12)
    a.fmadd_d(2, 0, 0, 2)
    a.str_d_idx(2, 10, 12)
    a.add_imm(12, 12, 1)
    a.b(".fit_acc_th")

    # Accumulate theta0_mean, q_mean, gamma_mean, and store q_draws[s, doff + j]
    a.label(".fit_acc_params")
    a.ldr_x(25, 28, FS_EQ_DOFF)
    a.ldr_x(26, 28, FS_KEPT)
    a.ldr_x(27, 28, FS_DTOT)
    a.mul(26, 26, 27)
    a.add(26, 26, 25)              # s * D_tot + doff
    a.ldr_x(9, 28, FS_THETA0_MEAN)
    a.add(9, 9, 25, lsl=3)
    a.ldr_x(10, 28, FS_Q_MEAN)
    a.add(10, 10, 25, lsl=3)
    a.ldr_x(11, 28, FS_GAMMA_MEAN)
    a.add(11, 11, 25, lsl=3)
    a.ldr_x(12, 28, FS_Q_DRAWS)
    a.add(12, 12, 26, lsl=3)
    a.ldr_x(13, 28, FS_WS_THETA0)
    a.ldr_x(14, 28, FS_WS_Q)
    a.ldr_x(15, 28, FS_WS_AUX1)
    a.movz(16, 0, 0)
    a.label(".fit_acc_pj")
    a.cmp(16, 22)
    a.b_cond("ge", ".fit_acc_h")
    a.ldr_d_idx(0, 13, 16)
    a.ldr_d_idx(1, 9, 16)
    a.fadd_d(1, 1, 0)
    a.str_d_idx(1, 9, 16)
    a.ldr_d_idx(0, 14, 16)
    a.str_d_idx(0, 12, 16)         # q_draws[s, doff+j]
    a.ldr_d_idx(1, 10, 16)
    a.fadd_d(1, 1, 0)
    a.str_d_idx(1, 10, 16)
    a.ldr_d_idx(0, 15, 16)
    a.ldr_d_idx(1, 11, 16)
    a.fadd_d(1, 1, 0)
    a.str_d_idx(1, 11, 16)
    a.add_imm(16, 16, 1)
    a.b(".fit_acc_pj")

    # Accumulate h_mean[i, t], h_var[i, t], store sigma2_eta_draws[s*M + i], and add pointwise ll to ll_mat[s*T + t]
    a.label(".fit_acc_h")
    a.ldr_x(19, 28, FS_EQ_I)
    a.ldr_x(20, 28, FS_M)
    a.ldr_x(21, 28, FS_KEPT)
    a.mul(9, 21, 20)
    a.add(9, 9, 19)                # s*M + i
    a.ldr_x(10, 28, FS_S2ETA_DRAWS)
    a.ldr_d(0, 28, FS_SV_STATE + 8)
    a.str_d_idx(0, 10, 9)

    a.mul(24, 19, 23)              # i * T_eff
    a.ldr_x(25, 28, FS_H_MEAN)
    a.add(25, 25, 24, lsl=3)       # &h_mean[i, 0]
    a.ldr_x(26, 28, FS_H_VAR)
    a.add(26, 26, 24, lsl=3)       # &h_var[i, 0]
    a.mul(24, 21, 23)              # s * T_eff
    a.ldr_x(27, 28, FS_LL_MAT)
    a.add(27, 27, 24, lsl=3)       # &ll_mat[s, 0]

    a.ldr_d_lit(8, -HALF_LOG_2PI)
    a.ldr_d_lit(9, -0.5)
    a.movz(19, 0, 0)               # t = 0
    a.label(".fit_acc_ht")
    a.cmp(19, 23)
    a.b_cond("ge", ".fit_save_irf")
    a.ldr_x(9, 28, FS_WS_H)
    a.ldr_d_idx(10, 9, 19)         # d10 = h[t]
    a.ldr_d_idx(1, 25, 19)
    a.fadd_d(1, 1, 10)
    a.str_d_idx(1, 25, 19)
    a.ldr_d_idx(2, 26, 19)
    a.fmadd_d(2, 10, 10, 2)
    a.str_d_idx(2, 26, 19)
    # ll_{i,t} = -0.5*log(2pi) - 0.5*(h[t] + u[t]^2 * exp(-h[t]))
    a.fneg_d(0, 10)
    a.bl("fn_exp")
    a.ldr_x(9, 28, FS_WS_U)
    a.ldr_d_idx(1, 9, 19)
    a.fmul_d(1, 1, 1)
    a.fmul_d(0, 0, 1)
    a.fadd_d(0, 0, 10)
    a.fmadd_d(0, 0, 9, 8)          # ll_{i,t}
    a.ldr_d_idx(1, 27, 19)
    a.fadd_d(1, 1, 0)
    a.str_d_idx(1, 27, 19)
    a.add_imm(19, 19, 1)
    a.b(".fit_acc_ht")

    # Save theta and h slices for requested IRF dates
    a.label(".fit_save_irf")
    a.ldr_x(24, 28, FS_NIRF)
    a.cbz(24, ".fit_iter_next")
    a.ldr_x(25, 28, FS_IRF_DATES)
    a.ldr_x(21, 28, FS_KEPT)
    a.ldr_x(20, 28, FS_M)
    a.ldr_x(26, 28, FS_DTOT)
    a.ldr_x(27, 28, FS_EQ_DOFF)
    a.ldr_x(19, 28, FS_EQ_I)
    a.movz(9, 0, 0)                # r = 0..n_irf-1
    a.label(".fit_sirf_r")
    a.cmp(9, 24)
    a.b_cond("ge", ".fit_iter_next")
    a.ldr_x_idx(10, 25, 9)         # t_r = irf_dates[r]
    # idx_sr = s * n_irf + r
    a.madd(11, 21, 24, 9)
    # Save h_i[t_r] -> irf_h[idx_sr * M + i]
    a.ldr_x(12, 28, FS_WS_H)
    a.ldr_d_idx(0, 12, 10)
    a.madd(13, 11, 20, 19)
    a.ldr_x(14, 28, FS_IRF_HBUF)
    a.str_d_idx(0, 14, 13)
    # Save theta_i[t_r, 0..d_i-1] -> irf_theta[idx_sr * D_tot + doff ..]
    a.madd(13, 11, 26, 27)
    a.ldr_x(14, 28, FS_IRF_THETA)
    a.add(0, 14, 13, lsl=3)        # dst
    a.mul(15, 10, 22)
    a.ldr_x(16, 28, FS_WS_THETA)
    a.add(1, 16, 15, lsl=3)        # src
    a.mov(2, 22)
    a.str_x(9, 28, FS_ITER + 16)   # save r temporarily in spare slot? NO! FS_ITER+16 = 1008 < 1024! Safe!
    a.bl("neon_copy_f64")
    a.ldr_x(9, 28, FS_ITER + 16)
    a.add_imm(9, 9, 1)
    a.b(".fit_sirf_r")

    a.label(".fit_iter_next")
    a.ldr_x(19, 28, FS_ITER)
    a.add_imm(19, 19, 1)
    a.str_x(19, 28, FS_ITER)
    a.b(".fit_gibbs_loop")

    # Advance to next equation i+1
    a.label(".fit_eq_finish")
    a.ldr_x(19, 28, FS_EQ_I)
    a.add_imm(19, 19, 1)
    a.str_x(19, 28, FS_EQ_I)
    a.ldr_x(20, 28, FS_EQ_DOFF)
    a.ldr_x(22, 28, FS_EQ_D)
    a.add(20, 20, 22)
    a.str_x(20, 28, FS_EQ_DOFF)
    a.ldr_x(23, 28, FS_TEFF)
    a.mul(21, 20, 23)
    a.str_x(21, 28, FS_EQ_TDOFF)
    a.b(".fit_eq_loop")

    # ---------------- Post-Processing Across All Equations ----------------
    a.label(".fit_post_all")
    a.ldr_x(19, 28, FS_TEFF)
    a.ldr_x(20, 28, FS_M)
    a.ldr_x(21, 28, FS_DTOT)
    a.ldr_x(22, 28, FS_NDRAWS)

    a.scvtf_d_x(8, 22)
    a.ldr_d_lit(9, 1.0)
    a.fdiv_d(8, 9, 8)              # d8 = inv_n = 1 / n_draws
    a.ldr_d_lit(9, 0.0)

    # 1. Finalize theta_mean & theta_var (T_eff * D_tot elements)
    a.mul(23, 19, 21)
    a.ldr_x(24, 28, FS_THETA_MEAN)
    a.ldr_x(25, 28, FS_THETA_VAR)
    a.movz(10, 0, 0)
    a.label(".fit_fin_th")
    a.cmp(10, 23)
    a.b_cond("ge", ".fit_fin_p")
    a.ldr_d_idx(0, 24, 10)
    a.fmul_d(0, 0, 8)
    a.str_d_idx(0, 24, 10)
    a.ldr_d_idx(1, 25, 10)
    a.fmul_d(1, 1, 8)
    a.fmsub_d(1, 0, 0, 1)
    a.fmax_d(1, 1, 9)
    a.str_d_idx(1, 25, 10)
    a.add_imm(10, 10, 1)
    a.b(".fit_fin_th")

    # 2. Finalize theta0_mean, q_mean, gamma_mean (D_tot elements) using NEON fmul.2d
    a.label(".fit_fin_p")
    a.ldr_x(0, 28, FS_THETA0_MEAN)
    a.mov(1, 0)
    a.fmov_d(0, 8)
    a.mov(2, 21)
    a.bl("neon_scale_f64")
    a.ldr_x(0, 28, FS_Q_MEAN)
    a.mov(1, 0)
    a.fmov_d(0, 8)
    a.mov(2, 21)
    a.bl("neon_scale_f64")
    a.ldr_x(0, 28, FS_GAMMA_MEAN)
    a.mov(1, 0)
    a.fmov_d(0, 8)
    a.mov(2, 21)
    a.bl("neon_scale_f64")

    # 3. Finalize h_mean & h_var (M * T_eff elements)
    a.label(".fit_fin_h")
    a.mul(23, 20, 19)
    a.ldr_x(24, 28, FS_H_MEAN)
    a.ldr_x(25, 28, FS_H_VAR)
    a.movz(10, 0, 0)
    a.label(".fit_fin_hloop")
    a.cmp(10, 23)
    a.b_cond("ge", ".fit_fin_ll")
    a.ldr_d_idx(0, 24, 10)
    a.fmul_d(0, 0, 8)
    a.str_d_idx(0, 24, 10)
    a.ldr_d_idx(1, 25, 10)
    a.fmul_d(1, 1, 8)
    a.fmsub_d(1, 0, 0, 1)
    a.fmax_d(1, 1, 9)
    a.str_d_idx(1, 25, 10)
    a.add_imm(10, 10, 1)
    a.b(".fit_fin_hloop")

    # 4. Compute loglik_draws[s] = sum_t ll_mat[s, t], and pointwise ll_mean, ll_var, lppd[t]
    a.label(".fit_fin_ll")
    a.ldr_x(24, 28, FS_LL_MAT)
    a.ldr_x(25, 28, FS_LL_DRAWS)
    a.movz(10, 0, 0)               # s = 0..n_draws-1
    a.label(".fit_ll_s")
    a.cmp(10, 22)
    a.b_cond("ge", ".fit_pw_t_init")
    a.mul(11, 10, 19)
    a.add(12, 24, 11, lsl=3)
    a.ldr_d_lit(0, 0.0)
    a.movz(13, 0, 0)
    a.label(".fit_ll_st")
    a.cmp(13, 19)
    a.b_cond("ge", ".fit_ll_s_store")
    a.ldr_d_idx(1, 12, 13)
    a.fadd_d(0, 0, 1)
    a.add_imm(13, 13, 1)
    a.b(".fit_ll_st")
    a.label(".fit_ll_s_store")
    a.str_d_idx(0, 25, 10)
    a.add_imm(10, 10, 1)
    a.b(".fit_ll_s")

    # Pointwise stats over t = 0..T_eff-1
    a.label(".fit_pw_t_init")
    a.ldr_x(25, 28, FS_PW_LL_MEAN)
    a.ldr_x(26, 28, FS_PW_LL_VAR)
    a.ldr_x(27, 28, FS_PW_LPPD)
    a.scvtf_d_x(0, 22)
    a.bl("fn_log")
    a.fmov_d(12, 0)                # d12 = log(n_draws)
    a.movz(23, 0, 0)               # t = 0
    a.label(".fit_pw_t")
    a.cmp(23, 19)
    a.b_cond("ge", ".fit_irf_all")
    # Pass 1: mean, second moment, max_ll
    a.ldr_d_lit(10, 0.0)           # sum
    a.ldr_d_lit(11, 0.0)           # sum2
    a.ldr_d_lit(13, -1e300)        # max_ll
    a.movz(10, 0, 0)               # s = 0
    a.label(".fit_pw_p1")
    a.cmp(10, 22)
    a.b_cond("ge", ".fit_pw_p2_init")
    a.madd(11, 10, 19, 23)         # s * T + t
    a.ldr_d_idx(0, 24, 11)
    a.fadd_d(10, 10, 0)
    a.fmadd_d(11, 0, 0, 11)
    a.fmax_d(13, 13, 0)
    a.add_imm(10, 10, 1)
    a.b(".fit_pw_p1")

    a.label(".fit_pw_p2_init")
    a.fmul_d(10, 10, 8)            # mean
    a.str_d_idx(10, 25, 23)
    a.fmul_d(11, 11, 8)
    a.fmsub_d(11, 10, 10, 11)      # var = E[x^2] - mean^2 (sample var adjusted in Python if needed)
    a.fmax_d(11, 11, 9)
    a.str_d_idx(11, 26, 23)

    # Pass 2: lppd[t] = max_ll + log(sum_s exp(ll[s,t] - max_ll)) - log(n_draws)
    a.ldr_d_lit(10, 0.0)           # sum_exp
    a.movz(14, 0, 0)               # s = 0
    a.str_x(14, 28, FS_ITER)       # reuse FS_ITER for s
    a.label(".fit_pw_p2")
    a.ldr_x(14, 28, FS_ITER)
    a.cmp(14, 22)
    a.b_cond("ge", ".fit_pw_lppd_store")
    a.madd(11, 14, 19, 23)
    a.ldr_d_idx(0, 24, 11)
    a.fsub_d(0, 0, 13)
    a.bl("fn_exp")
    a.fadd_d(10, 10, 0)
    a.ldr_x(14, 28, FS_ITER)
    a.add_imm(14, 14, 1)
    a.str_x(14, 28, FS_ITER)
    a.b(".fit_pw_p2")

    a.label(".fit_pw_lppd_store")
    a.fmov_d(0, 10)
    a.bl("fn_log")
    a.fadd_d(0, 0, 13)
    a.fsub_d(0, 0, 12)
    a.str_d_idx(0, 27, 23)
    a.add_imm(23, 23, 1)
    a.b(".fit_pw_t")

    # 5. Compute time-varying IRFs for all (s, r) pairs
    a.label(".fit_irf_all")
    a.ldr_x(23, 28, FS_NIRF)
    a.cbz(23, ".fit_write_out")
    a.mul(24, 22, 23)              # total = n_draws * n_irf
    a.ldr_x(25, 28, FS_IRF_H)      # H
    a.add_imm(26, 25, 1)
    a.mul(26, 26, 20)
    a.mul(26, 26, 20)              # irf_stride = (H+1)*M*M
    a.movz(19, 0, 0)               # idx = 0..total-1
    a.label(".fit_irf_loop")
    a.cmp(19, 24)
    a.b_cond("ge", ".fit_write_out")
    a.mul(9, 19, 21)               # idx * D_tot
    a.ldr_x(10, 28, FS_IRF_THETA)
    a.add(0, 10, 9, lsl=3)         # theta_slice
    a.mul(9, 19, 20)               # idx * M
    a.ldr_x(10, 28, FS_IRF_HBUF)
    a.add(1, 10, 9, lsl=3)         # h_slice
    a.mul(9, 19, 26)               # idx * irf_stride
    a.ldr_x(10, 28, FS_IRF_DRAWS)
    a.add(2, 10, 9, lsl=3)         # irf_out
    a.mov(3, 20)                   # M
    a.ldr_x(4, 28, FS_P)           # p
    a.mov(5, 25)                   # H
    a.ldr_x(6, 28, FS_IRF_SCRATCH)
    a.bl("compute_irf_draw")
    a.add_imm(19, 19, 1)
    a.b(".fit_irf_loop")

    # Write entire contiguous output payload in one call and exit(0)!
    a.label(".fit_write_out")
    a.ldr_x(0, 28, FS_OUT_BASE)
    a.ldr_x(1, 28, FS_OUT_BYTES)
    a.bl("write_all")
    a.movz(0, 0, 0)
    a.b("sys_exit")

