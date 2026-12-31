"""AArch64+NEON kernel primitives: Darwin syscalls, FP64 exp/log, xoshiro256**, Gamma, Beta, GIG."""

from __future__ import annotations

import math

from .arm64_asm import SP, Arm64Asm

# Darwin ARM64 syscall numbers
SYS_EXIT = 1
SYS_READ = 3
SYS_WRITE = 4
SYS_MMAP = 197


def emit_math_and_syscalls(a: Arm64Asm) -> None:
    """Emit all Darwin syscall helpers, FP64 math, and PRNG/distribution routines."""
    _emit_syscalls(a)
    _emit_fn_exp(a)
    _emit_fn_log(a)
    _emit_rng_core(a)
    _emit_rng_normal(a)
    _emit_rng_gamma(a)
    _emit_rng_beta(a)
    _emit_rng_gig(a)


def _emit_syscalls(a: Arm64Asm) -> None:
    # sys_exit(x0=code)
    a.label("sys_exit")
    a.movz(16, SYS_EXIT, 0)
    a.svc(0x80)

    # sys_mmap(x0=nbytes) -> x0=ptr
    a.label("sys_mmap")
    a.mov(1, 0)            # x1 = length
    a.movz(0, 0, 0)        # x0 = addr = NULL
    a.movz(2, 3, 0)        # x2 = PROT_READ | PROT_WRITE
    a.movz(3, 0x1002, 0)   # x3 = MAP_PRIVATE | MAP_ANON
    a.movn(4, 0, 0)        # x4 = -1 (fd)
    a.movz(5, 0, 0)        # x5 = offset = 0
    a.movz(16, SYS_MMAP, 0)
    a.svc(0x80)
    a.b_cond("cc", ".mmap_ok")
    a.movz(0, 11, 0)
    a.b("sys_exit")
    a.label(".mmap_ok")
    a.ret()

    # read_all(x0=buf, x1=nbytes)
    a.label("read_all")
    a.prologue(saved_x=(19, 20))
    a.mov(19, 0)  # buf
    a.mov(20, 1)  # rem
    a.label(".read_loop")
    a.cbz(20, ".read_done")
    a.movz(0, 0, 0)   # fd = stdin
    a.mov(1, 19)
    a.mov(2, 20)
    a.movz(16, SYS_READ, 0)
    a.svc(0x80)
    a.b_cond("cs", ".read_err")
    a.cbz(0, ".read_err")
    a.add(19, 19, 0)
    a.sub(20, 20, 0)
    a.b(".read_loop")
    a.label(".read_err")
    a.movz(0, 12, 0)
    a.b("sys_exit")
    a.label(".read_done")
    a.epilogue(saved_x=(19, 20))

    # write_all(x0=buf, x1=nbytes)
    a.label("write_all")
    a.prologue(saved_x=(19, 20))
    a.mov(19, 0)
    a.mov(20, 1)
    a.label(".write_loop")
    a.cbz(20, ".write_done")
    a.movz(0, 1, 0)   # fd = stdout
    a.mov(1, 19)
    a.mov(2, 20)
    a.movz(16, SYS_WRITE, 0)
    a.svc(0x80)
    a.b_cond("cs", ".write_err")
    a.cbz(0, ".write_err")
    a.add(19, 19, 0)
    a.sub(20, 20, 0)
    a.b(".write_loop")
    a.label(".write_err")
    a.movz(0, 13, 0)
    a.b("sys_exit")
    a.label(".write_done")
    a.epilogue(saved_x=(19, 20))


def _emit_fn_exp(a: Arm64Asm) -> None:
    """fn_exp(d0=x) -> d0=exp(x). Pure leaf, <1e-15 relative error across [-708, 709].
    Clobbers: x9, x10, d0..d5. Preserves all other registers.
    """
    a.label("fn_exp")
    # Clamp x to [-708.0, 709.0]
    a.ldr_d_lit(1, -708.0)
    a.fmax_d(0, 0, 1)
    a.ldr_d_lit(1, 709.0)
    a.fmin_d(0, 0, 1)

    # k = round(x / ln(2))
    a.ldr_d_lit(1, 1.0 / math.log(2.0))
    a.fmul_d(2, 0, 1)
    a.frintn_d(2, 2)         # d2 = k (float)
    a.fcvtzs_x_d(9, 2)       # x9 = k (int64)

    # Cody-Waite split: r = (x - k * LN2_HI) - k * LN2_LO
    # LN2_HI = 0x3fe62e42fee00000 = 6.93147180369123816490e-01
    # LN2_LO = 0x3dea39ef35793c76 = 1.90821492927058770002e-10
    a.ldr_d_lit(3, 6.93147180369123816490e-01)
    a.fmsub_d(0, 2, 3, 0)    # d0 = x - k * LN2_HI
    a.ldr_d_lit(3, 1.90821492927058770002e-10)
    a.fmsub_d(0, 2, 3, 0)    # d0 = r in [-ln(2)/2, ln(2)/2]

    # Horner evaluation of sum_{j=0}^{12} r^j / j!
    a.ldr_d_lit(1, 1.0 / math.factorial(12))
    for j in range(11, 0, -1):
        a.ldr_d_lit(3, 1.0 / math.factorial(j))
        a.fmadd_d(1, 1, 0, 3)
    a.ldr_d_lit(3, 1.0)
    a.fmadd_d(0, 1, 0, 3)    # d0 = exp(r)

    # Scale by 2^k safely (handle k < -1022 by splitting in two factors if needed)
    a.mov_imm64(10, -1022)
    a.cmp(9, 10)
    a.b_cond("ge", ".exp_normal_scale")
    # Split: k = -512 + (k + 512)
    a.add_imm(9, 9, 512)
    a.mov_imm64(10, 511)     # 1023 - 512 = 511
    a.lsl_imm(10, 10, 52)
    a.fmov_d_x(4, 10)
    a.fmul_d(0, 0, 4)

    a.label(".exp_normal_scale")
    a.add_imm(9, 9, 1023)
    a.lsl_imm(9, 9, 52)
    a.fmov_d_x(4, 9)
    a.fmul_d(0, 0, 4)
    a.ret()


def _emit_fn_log(a: Arm64Asm) -> None:
    """fn_log(d0=x) -> d0=ln(x). Pure leaf, <1e-15 relative error for x > 0.
    Clobbers: x9, x10, x11, d0..d6. Preserves all other registers.
    """
    a.label("fn_log")
    a.ldr_d_lit(1, 1e-300)
    a.fmax_d(0, 0, 1)

    # Decompose x = m * 2^e, m in [1, 2)
    a.fmov_x_d(9, 0)
    a.lsr_imm(10, 9, 52)
    a.sub_imm(10, 10, 1023)  # x10 = e (signed)
    a.mov_imm64(11, (1 << 52) - 1)
    a.and_reg(9, 9, 11)
    a.mov_imm64(11, 1023 << 52)
    a.orr(9, 9, 11)
    a.fmov_d_x(0, 9)         # d0 = m in [1, 2)

    # If m > sqrt(2), m *= 0.5 and e += 1 so m in [1/sqrt(2), sqrt(2)]
    a.ldr_d_lit(1, math.sqrt(2.0))
    a.fcmp_d(0, 1)
    a.b_cond("le", ".log_reduced")
    a.ldr_d_lit(2, 0.5)
    a.fmul_d(0, 0, 2)
    a.add_imm(10, 10, 1)

    a.label(".log_reduced")
    # t = (m - 1) / (m + 1), |t| <= 0.171573
    a.ldr_d_lit(1, 1.0)
    a.fsub_d(2, 0, 1)        # m - 1
    a.fadd_d(3, 0, 1)        # m + 1
    a.fdiv_d(2, 2, 3)        # d2 = t
    a.fmul_d(3, 2, 2)        # d3 = t^2

    # P(t^2) = 1 + t^2/3 + t^4/5 + ... + t^16/17 via Horner
    a.ldr_d_lit(4, 1.0 / 17.0)
    for denom in (15, 13, 11, 9, 7, 5, 3):
        a.ldr_d_lit(5, 1.0 / float(denom))
        a.fmadd_d(4, 4, 3, 5)
    a.ldr_d_lit(5, 1.0)
    a.fmadd_d(4, 4, 3, 5)

    # ln(m) = 2 * t * P(t^2)
    a.fadd_d(2, 2, 2)        # 2 * t
    a.fmul_d(0, 2, 4)        # d0 = ln(m)

    # ln(x) = e * ln(2) + ln(m)
    a.scvtf_d_x(5, 10)
    a.ldr_d_lit(6, math.log(2.0))
    a.fmadd_d(0, 5, 6, 0)
    a.ret()


def _emit_inline_xoshiro_uniform(a: Arm64Asm, rng_reg: int, out_d: int) -> None:
    """Emit inline xoshiro256** -> uniform double in [0, 1) into out_d.
    Clobbers: x9..x14, d16. Preserves rng_reg and all other registers.
    """
    a.ldr_x(9, rng_reg, 0)
    a.ldr_x(10, rng_reg, 8)
    a.ldr_x(11, rng_reg, 16)
    a.ldr_x(12, rng_reg, 24)
    _emit_uniform_step(a, 9, 10, 11, 12, out_d)
    a.str_x(9, rng_reg, 0)
    a.str_x(10, rng_reg, 8)
    a.str_x(11, rng_reg, 16)
    a.str_x(12, rng_reg, 24)


def _emit_uniform_step(a, s0, s1, s2, s3, out_d):
    a.add(13, s1, s1, lsl=2)  # s1 * 5
    a.ror_imm(13, 13, 64 - 7)
    a.add(13, 13, 13, lsl=3)  # * 9
    a.lsl_imm(14, s1, 17)
    a.eor(s2, s2, s0)
    a.eor(s3, s3, s1)
    a.eor(s1, s1, s2)
    a.eor(s0, s0, s3)
    a.eor(s2, s2, 14)
    a.ror_imm(s3, s3, 64 - 45)
    a.lsr_imm(13, 13, 11)
    a.ucvtf_d_x(out_d, 13)
    a.ldr_d_lit(16, 1.0 / float(1 << 53))
    a.fmul_d(out_d, out_d, 16)


def _emit_rng_core(a: Arm64Asm) -> None:
    """Emit rng_seed (SplitMix64), rng_u64 (xoshiro256**), and rng_uniform (inline leaf)."""
    # rng_seed(x0=rng_ptr, x1=seed_u64)
    a.label("rng_seed")
    a.mov(9, 1)  # state = seed
    a.mov_imm64(11, 0x9E3779B97F4A7C15)
    a.mov_imm64(12, 0xBF58476D1CE4E5B9)
    a.mov_imm64(13, 0x94D049BB133111EB)
    for idx in range(4):
        a.add(9, 9, 11)
        a.mov(10, 9)
        a.lsr_imm(14, 10, 30)
        a.eor(10, 10, 14)
        a.mul(10, 10, 12)
        a.lsr_imm(14, 10, 27)
        a.eor(10, 10, 14)
        a.mul(10, 10, 13)
        a.lsr_imm(14, 10, 31)
        a.eor(10, 10, 14)
        a.str_x(10, 0, idx * 8)
    a.movz(10, 0, 0)
    a.str_x(10, 0, 32)  # has_spare = 0
    a.str_x(10, 0, 40)  # spare = 0.0
    a.ret()

    # rng_u64(x0=rng_ptr) -> x0=u64  (pure leaf, preserves x1..x7 and all FP regs)
    a.label("rng_u64")
    a.ldr_x(9, 0, 0)
    a.ldr_x(10, 0, 8)
    a.ldr_x(11, 0, 16)
    a.ldr_x(12, 0, 24)
    a.add(13, 10, 10, lsl=2)
    a.ror_imm(13, 13, 64 - 7)
    a.add(13, 13, 13, lsl=3)
    a.lsl_imm(14, 10, 17)
    a.eor(11, 11, 9)
    a.eor(12, 12, 10)
    a.eor(10, 10, 11)
    a.eor(9, 9, 12)
    a.eor(11, 11, 14)
    a.ror_imm(12, 12, 64 - 45)
    a.str_x(9, 0, 0)
    a.str_x(10, 0, 8)
    a.str_x(11, 0, 16)
    a.str_x(12, 0, 24)
    a.mov(0, 13)
    a.ret()

    # rng_uniform(x0=rng_ptr) -> d0 in [0, 1) (pure leaf, zero stack frame!)
    a.label("rng_uniform")
    _emit_inline_xoshiro_uniform(a, 0, 0)
    a.ret()


def _emit_rng_normal(a: Arm64Asm) -> None:
    """rng_normal(x0=rng_ptr) -> d0 ~ N(0, 1) via fast-path leaf + inline xoshiro256**."""
    a.label("rng_normal")
    # Fast path: if has_spare != 0, return spare in 4 instructions with ZERO stack frame!
    a.ldr_x(9, 0, 32)
    a.cbz(9, ".norm_slow")
    a.movz(9, 0, 0)
    a.str_x(9, 0, 32)
    a.ldr_d(0, 0, 40)
    a.ret()

    a.label(".norm_slow")
    a.mov(15, 30)  # fn_log preserves x15 and d17..19
    a.ldp_x(4, 5, 0)
    a.ldp_x(6, 7, 0, 16)
    _emit_normal_pair(a)
    a.stp_x(4, 5, 0)
    a.stp_x(6, 7, 0, 16)
    a.str_d(1, 0, 40)
    a.movz(9, 1, 0)
    a.str_x(9, 0, 32)
    a.fmul_d(0, 17, 0)  # return u * mul
    a.mov(30, 15)
    a.ret()

    # x0 RNG, x1 v, x2 result, x3 count. Carry the four PRNG words
    # across the entire path and fuse the Gaussian perturbation with stores.
    a.label("rng_perturb")
    a.mov(15, 30)
    a.ldr_x(9, 0, 32)
    a.cbz(9, ".perturb_init")
    a.str_x(31, 0, 32)
    a.ldr_d(0, 0, 40)
    a.ldr_d(1, 1, 0)
    a.fadd_d(0, 0, 1)
    a.str_d(0, 2, 0)
    a.add_imm(1, 1, 8)
    a.add_imm(2, 2, 8)
    a.sub_imm(3, 3, 1)
    a.cbz(3, ".perturb_ret")
    a.label(".perturb_init")
    a.ldp_x(4, 5, 0)
    a.ldp_x(6, 7, 0, 16)
    a.label(".perturb_pair")
    _emit_normal_pair(a)
    a.fmul_d(0, 17, 0)
    a.cmp_imm(3, 1)
    a.b_cond("eq", ".perturb_tail")
    a.ldp_d(2, 3, 1)
    a.fadd_d(0, 0, 2)
    a.fadd_d(1, 1, 3)
    a.stp_d(0, 1, 2)
    a.add_imm(1, 1, 16)
    a.add_imm(2, 2, 16)
    a.sub_imm(3, 3, 2)
    a.cbnz(3, ".perturb_pair")
    a.b(".perturb_save")
    a.label(".perturb_tail")
    a.str_x(3, 0, 32)
    a.str_d(1, 0, 40)
    a.ldr_d(1, 1, 0)
    a.fadd_d(0, 0, 1)
    a.str_d(0, 2, 0)
    a.label(".perturb_save")
    a.stp_x(4, 5, 0)
    a.stp_x(6, 7, 0, 16)
    a.label(".perturb_ret")
    a.mov(30, 15)
    a.ret()


def _emit_normal_pair(a):
    retry = a.new_label("polar")
    a.label(retry)
    _emit_uniform_step(a, 4, 5, 6, 7, 0)
    a.fadd_d(0, 0, 0)
    a.ldr_d_lit(1, 1.0)
    a.fsub_d(17, 0, 1)        # d17 = u in [-1, 1)

    _emit_uniform_step(a, 4, 5, 6, 7, 0)
    a.fadd_d(0, 0, 0)
    a.ldr_d_lit(1, 1.0)
    a.fsub_d(18, 0, 1)  # d18 = v in [-1, 1)

    a.fmul_d(19, 17, 17)
    a.fmadd_d(19, 18, 18, 19)  # d19 = s = u^2 + v^2

    a.fcmp_d_zero(19)
    a.b_cond("le", retry)
    a.ldr_d_lit(1, 1.0)
    a.fcmp_d(19, 1)
    a.b_cond("ge", retry)

    # mul = sqrt(-2 * log(s) / s)
    a.fmov_d(0, 19)
    a.bl("fn_log")
    a.ldr_d_lit(1, -2.0)
    a.fmul_d(0, 0, 1)
    a.fdiv_d(0, 0, 19)
    a.fsqrt_d(0, 0)

    a.fmul_d(1, 18, 0)        # spare = v * mul


def _emit_rng_gamma(a: Arm64Asm) -> None:
    """rng_gamma(x0=rng_ptr, d0=shape, d1=rate) -> d0 ~ Gamma(shape, rate).
    Marsaglia & Tsang (2000), supporting shape < 1 via boost.
    """
    a.label("rng_gamma")
    a.prologue(saved_x=(19, 20), saved_d=(8, 9, 10, 11, 12, 13))
    a.mov(19, 0)      # rng_ptr
    a.fmov_d(8, 0)    # d8 = orig shape
    a.fmov_d(9, 1)    # d9 = rate
    a.movz(20, 0, 0)  # x20 = boost_flag (1 if shape < 1)

    a.ldr_d_lit(2, 1.0)
    a.fcmp_d(8, 2)
    a.b_cond("ge", ".gam_ge1")
    a.movz(20, 1, 0)
    a.fadd_d(10, 8, 2)   # working shape = shape + 1
    a.b(".gam_setup")

    a.label(".gam_ge1")
    a.fmov_d(10, 8)

    a.label(".gam_setup")
    # d10 = d = shape_work - 1/3; d11 = c = 1 / sqrt(9 * d)
    a.ldr_d_lit(2, 1.0 / 3.0)
    a.fsub_d(10, 10, 2)
    a.ldr_d_lit(2, 9.0)
    a.fmul_d(11, 10, 2)
    a.fsqrt_d(11, 11)
    a.ldr_d_lit(2, 1.0)
    a.fdiv_d(11, 2, 11)

    a.label(".gam_loop")
    a.mov(0, 19)
    a.bl("rng_normal")
    a.fmov_d(12, 0)          # d12 = x
    a.ldr_d_lit(2, 1.0)
    a.fmadd_d(13, 11, 12, 2) # d13 = 1 + c * x
    a.fcmp_d_zero(13)
    a.b_cond("le", ".gam_loop")

    # v = (1 + c*x)^3
    a.fmul_d(2, 13, 13)
    a.fmul_d(13, 2, 13)      # d13 = v

    # u = uniform()
    a.mov(0, 19)
    a.bl("rng_uniform")      # d0 = u

    # Fast squeeze: u < 1 - 0.0331 * x^4
    a.fmul_d(2, 12, 12)      # x^2
    a.fmul_d(3, 2, 2)        # x^4
    a.ldr_d_lit(4, 0.0331)
    a.ldr_d_lit(5, 1.0)
    a.fmsub_d(4, 4, 3, 5)    # 1 - 0.0331 * x^4
    a.fcmp_d(0, 4)
    a.b_cond("lt", ".gam_accept")

    # Exact check: log(u) < 0.5*x^2 + d*(1 - v + log(v))
    a.fmov_d(16, 0)          # save u across fn_log? No, compute log(u) first!
    a.bl("fn_log")
    a.fmov_d(16, 0)          # d16 = log(u) (fn_log only clobbers d0..d6!)
    a.fmov_d(0, 13)
    a.bl("fn_log")           # d0 = log(v)
    a.ldr_d_lit(2, 1.0)
    a.fsub_d(2, 2, 13)       # 1 - v
    a.fadd_d(0, 0, 2)        # 1 - v + log(v)
    a.fmul_d(0, 0, 10)       # d * (1 - v + log(v))
    a.fmul_d(2, 12, 12)      # x^2
    a.ldr_d_lit(3, 0.5)
    a.fmadd_d(0, 2, 3, 0)    # rhs
    a.fcmp_d(16, 0)
    a.b_cond("ge", ".gam_loop")

    a.label(".gam_accept")
    a.fmul_d(12, 10, 13)     # d12 = d * v (Gamma(shape_work, 1))
    a.cbz(20, ".gam_scale")
    # Boost factor: U^(1/shape) = exp(log(U)/shape)
    a.mov(0, 19)
    a.bl("rng_uniform")
    a.bl("fn_log")
    a.fdiv_d(0, 0, 8)
    a.bl("fn_exp")
    a.fmul_d(12, 12, 0)

    a.label(".gam_scale")
    a.fdiv_d(0, 12, 9)       # return val / rate
    a.epilogue(saved_x=(19, 20), saved_d=(8, 9, 10, 11, 12, 13))


def _emit_rng_beta(a: Arm64Asm) -> None:
    """rng_beta(x0=rng_ptr, d0=a, d1=b) -> d0 ~ Beta(a, b)."""
    a.label("rng_beta")
    a.prologue(saved_x=(19,), saved_d=(8, 9))
    a.mov(19, 0)
    a.fmov_d(8, 1)           # save b
    a.ldr_d_lit(1, 1.0)
    a.bl("rng_gamma")
    a.fmov_d(9, 0)           # d9 = G1
    a.mov(0, 19)
    a.fmov_d(0, 8)
    a.ldr_d_lit(1, 1.0)
    a.bl("rng_gamma")        # d0 = G2
    a.fadd_d(1, 9, 0)
    a.fdiv_d(0, 9, 1)
    a.epilogue(saved_x=(19,), saved_d=(8, 9))


def _emit_rng_gig(a: Arm64Asm) -> None:
    """rng_gig(x0=rng_ptr, d0=p, d1=a, d2=b) -> d0 ~ GIG(p, a, b).

    Exact log-concave 3-piece tangent rejection sampler in log-space y = log(z/z0),
    where psi(t) = a_c*(t - exp(t) + 1) + b_c*(-t - exp(-t) + 1) is strictly concave
    for all p >= 0, omega > 0 (~1.08 avg iterations per draw).
    """
    # Stack frame layout (128 bytes):
    #   [SP+0]  a_c       [SP+8]  b_c
    #   [SP+16] z0        [SP+24] beta
    #   [SP+32] x_L       [SP+40] x_R
    #   [SP+48] s_L       [SP+56] s_R
    #   [SP+64] A_L       [SP+72] A_M
    #   [SP+80] A_R       [SP+88] A_tot
    #   [SP+96] t_cur     [SP+104] env_cur
    FRAME = 128
    a.label("rng_gig")
    a.prologue(saved_x=(19, 20, 21), saved_d=(8, 9, 10, 11, 12, 13, 14, 15), frame_bytes=FRAME)
    a.mov(19, 0)             # rng_ptr
    a.movz(20, 0, 0)         # flip = 0

    # Clamp a, b >= 1e-18
    a.ldr_d_lit(3, 1e-18)
    a.fmax_d(1, 1, 3)
    a.fmax_d(2, 2, 3)

    # If p < 0: flip=1, p=-p, swap(a, b)
    a.fcmp_d_zero(0)
    a.b_cond("ge", ".gig_p_pos")
    a.movz(20, 1, 0)
    a.fneg_d(0, 0)
    a.fmov_d(3, 1)
    a.fmov_d(1, 2)
    a.fmov_d(2, 3)

    a.label(".gig_p_pos")
    # d8=p, d9=omega=sqrt(a*b), d10=beta=sqrt(b/a)
    a.fmov_d(8, 0)
    a.fmul_d(9, 1, 2)
    a.fsqrt_d(9, 9)
    a.fdiv_d(10, 2, 1)
    a.fsqrt_d(10, 10)
    a.str_d(10, SP, 24)      # beta

    # r = sqrt(p^2 + omega^2)
    a.fmul_d(11, 8, 8)
    a.fmadd_d(11, 9, 9, 11)
    a.fsqrt_d(11, 11)        # d11 = r

    # z0 = (p + r) / omega
    a.fadd_d(12, 8, 11)
    a.fdiv_d(12, 12, 9)      # d12 = z0
    a.str_d(12, SP, 16)

    # a_c = 0.5 * omega * z0, b_c = 0.5 * omega / z0
    a.ldr_d_lit(3, 0.5)
    a.fmul_d(4, 3, 9)        # 0.5 * omega
    a.fmul_d(13, 4, 12)      # d13 = a_c
    a.fdiv_d(14, 4, 12)      # d14 = b_c
    a.str_d(13, SP, 0)
    a.str_d(14, SP, 8)

    # Initial t_R = sqrt(2 / r); if > 1.0 use log(1 + 1 / max(a_c, 1e-12))
    a.ldr_d_lit(3, 2.0)
    a.fdiv_d(15, 3, 11)
    a.fsqrt_d(15, 15)        # d15 = t_R
    a.ldr_d_lit(3, 1.0)
    a.fcmp_d(15, 3)
    a.b_cond("le", ".gig_tR_newton")
    a.ldr_d_lit(4, 1e-12)
    a.fmax_d(5, 13, 4)
    a.fdiv_d(0, 3, 5)
    a.fadd_d(0, 0, 3)
    a.bl("fn_log")
    a.fmov_d(15, 0)

    # 4 safeguarded Newton steps for psi(t_R) + 1 = 0
    a.label(".gig_tR_newton")
    a.movz(21, 4, 0)
    a.label(".gig_tR_loop")
    a.fmov_d(0, 15)
    a.bl("fn_exp")
    a.fmov_d(8, 0)           # d8 = exp(t_R)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(9, 1, 8)        # d9 = exp(-t_R)
    # psi = a_c*(t - e^t + 1) + b_c*(-t - e^-t + 1)
    a.fsub_d(2, 15, 8)
    a.fadd_d(2, 2, 1)
    a.fmul_d(2, 2, 13)
    a.fneg_d(3, 15)
    a.fsub_d(3, 3, 9)
    a.fadd_d(3, 3, 1)
    a.fmadd_d(2, 3, 14, 2)   # d2 = psi(t_R)
    a.fadd_d(2, 2, 1)        # f = psi + 1
    # dpsi = a_c*(1 - e^t) + b_c*(-1 + e^-t)
    a.fsub_d(3, 1, 8)
    a.fmul_d(3, 3, 13)
    a.fsub_d(4, 9, 1)
    a.fmadd_d(3, 4, 14, 3)   # d3 = dpsi(t_R) < 0
    a.ldr_d_lit(4, -1e-15)
    a.fcmp_d(3, 4)
    a.b_cond("ge", ".gig_tR_next")
    a.fdiv_d(4, 2, 3)
    a.fsub_d(4, 15, 4)       # cand
    a.ldr_d_lit(5, 0.1)
    a.fmul_d(5, 5, 15)
    a.fcmp_d(4, 5)
    a.b_cond("le", ".gig_tR_next")
    a.fmov_d(15, 4)
    a.label(".gig_tR_next")
    a.sub_imm(21, 21, 1)
    a.cbnz(21, ".gig_tR_loop")

    # Compute final psi(t_R), s_R = dpsi(t_R), x_R = t_R - psi(t_R)/s_R
    a.fmov_d(0, 15)
    a.bl("fn_exp")
    a.fmov_d(8, 0)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(9, 1, 8)
    a.fsub_d(2, 15, 8)
    a.fadd_d(2, 2, 1)
    a.fmul_d(2, 2, 13)
    a.fneg_d(3, 15)
    a.fsub_d(3, 3, 9)
    a.fadd_d(3, 3, 1)
    a.fmadd_d(2, 3, 14, 2)   # psi(t_R)
    a.fsub_d(3, 1, 8)
    a.fmul_d(3, 3, 13)
    a.fsub_d(4, 9, 1)
    a.fmadd_d(3, 4, 14, 3)   # s_R < 0
    a.str_d(3, SP, 56)       # s_R
    a.fdiv_d(4, 2, 3)
    a.fsub_d(4, 15, 4)       # x_R
    a.str_d(4, SP, 40)

    # Initial t_L = -sqrt(2 / r); if < -1.0 use -log(1 + 1 / max(b_c, 1e-12))
    a.ldr_d_lit(3, 2.0)
    a.fdiv_d(15, 3, 11)
    a.fsqrt_d(15, 15)
    a.fneg_d(15, 15)         # d15 = t_L < 0
    a.ldr_d_lit(3, -1.0)
    a.fcmp_d(15, 3)
    a.b_cond("ge", ".gig_tL_newton")
    a.ldr_d_lit(3, 1.0)
    a.ldr_d_lit(4, 1e-12)
    a.fmax_d(5, 14, 4)
    a.fdiv_d(0, 3, 5)
    a.fadd_d(0, 0, 3)
    a.bl("fn_log")
    a.fneg_d(15, 0)

    # 4 safeguarded Newton steps for psi(t_L) + 1 = 0
    a.label(".gig_tL_newton")
    a.movz(21, 4, 0)
    a.label(".gig_tL_loop")
    a.fmov_d(0, 15)
    a.bl("fn_exp")
    a.fmov_d(8, 0)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(9, 1, 8)
    a.fsub_d(2, 15, 8)
    a.fadd_d(2, 2, 1)
    a.fmul_d(2, 2, 13)
    a.fneg_d(3, 15)
    a.fsub_d(3, 3, 9)
    a.fadd_d(3, 3, 1)
    a.fmadd_d(2, 3, 14, 2)
    a.fadd_d(2, 2, 1)        # f = psi + 1
    a.fsub_d(3, 1, 8)
    a.fmul_d(3, 3, 13)
    a.fsub_d(4, 9, 1)
    a.fmadd_d(3, 4, 14, 3)   # dpsi(t_L) > 0
    a.ldr_d_lit(4, 1e-15)
    a.fcmp_d(3, 4)
    a.b_cond("le", ".gig_tL_next")
    a.fdiv_d(4, 2, 3)
    a.fsub_d(4, 15, 4)
    a.ldr_d_lit(5, 0.1)
    a.fmul_d(5, 5, 15)       # 0.1 * t_L (negative)
    a.fcmp_d(4, 5)
    a.b_cond("ge", ".gig_tL_next")
    a.fmov_d(15, 4)
    a.label(".gig_tL_next")
    a.sub_imm(21, 21, 1)
    a.cbnz(21, ".gig_tL_loop")

    # Final psi(t_L), s_L, x_L
    a.fmov_d(0, 15)
    a.bl("fn_exp")
    a.fmov_d(8, 0)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(9, 1, 8)
    a.fsub_d(2, 15, 8)
    a.fadd_d(2, 2, 1)
    a.fmul_d(2, 2, 13)
    a.fneg_d(3, 15)
    a.fsub_d(3, 3, 9)
    a.fadd_d(3, 3, 1)
    a.fmadd_d(2, 3, 14, 2)   # psi(t_L)
    a.fsub_d(3, 1, 8)
    a.fmul_d(3, 3, 13)
    a.fsub_d(4, 9, 1)
    a.fmadd_d(3, 4, 14, 3)   # s_L > 0
    a.str_d(3, SP, 48)
    a.fdiv_d(4, 2, 3)
    a.fsub_d(4, 15, 4)       # x_L
    a.str_d(4, SP, 32)

    # Areas: A_L = 1/s_L, A_M = x_R - x_L, A_R = -1/s_R, A_tot = A_L + A_M + A_R
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(5, 1, 3)        # A_L
    a.str_d(5, SP, 64)
    a.ldr_d(6, SP, 40)       # x_R
    a.fsub_d(6, 6, 4)        # A_M = x_R - x_L
    a.str_d(6, SP, 72)
    a.ldr_d(7, SP, 56)       # s_R (< 0)
    a.fneg_d(7, 7)
    a.fdiv_d(7, 1, 7)        # A_R = -1/s_R
    a.str_d(7, SP, 80)
    a.fadd_d(8, 5, 6)
    a.fadd_d(8, 8, 7)        # A_tot
    a.str_d(8, SP, 88)

    # Rejection sampling loop (d13=a_c, d14=b_c remain live!)
    a.label(".gig_rej")
    a.mov(0, 19)
    a.bl("rng_uniform")
    a.ldr_d(8, SP, 88)       # A_tot
    a.fmul_d(8, 0, 8)        # u = U * A_tot

    a.ldr_d(9, SP, 64)       # A_L
    a.fcmp_d(8, 9)
    a.b_cond("ge", ".gig_try_mid")
    # Left tail
    a.fdiv_d(0, 8, 9)
    a.bl("fn_log")
    a.ldr_d(1, SP, 48)       # s_L
    a.fdiv_d(2, 0, 1)        # log(q)/s_L
    a.ldr_d(3, SP, 32)       # x_L
    a.fadd_d(10, 3, 2)       # t = x_L + log(q)/s_L
    a.fmov_d(11, 0)          # env = log(q) = s_L * (t - x_L)
    a.b(".gig_eval_psi")

    a.label(".gig_try_mid")
    a.fsub_d(8, 8, 9)        # u - A_L
    a.ldr_d(9, SP, 72)       # A_M
    a.fcmp_d(8, 9)
    a.b_cond("ge", ".gig_right")
    # Middle uniform piece
    a.ldr_d(3, SP, 32)       # x_L
    a.fadd_d(10, 3, 8)       # t = x_L + (u - A_L)
    a.ldr_d_lit(11, 0.0)     # env = 0.0
    a.b(".gig_eval_psi")

    a.label(".gig_right")
    a.fsub_d(8, 8, 9)        # u - A_L - A_M
    a.ldr_d(9, SP, 80)       # A_R
    a.fdiv_d(0, 8, 9)
    a.bl("fn_log")
    a.ldr_d(1, SP, 56)       # s_R (< 0)
    a.fdiv_d(2, 0, 1)        # log(q) / s_R (> 0)
    a.ldr_d(3, SP, 40)       # x_R
    a.fadd_d(10, 3, 2)       # t = x_R + log(q)/s_R
    a.fmov_d(11, 0)          # env = log(q)

    a.label(".gig_eval_psi")
    # Guard |t| > 500 -> reject immediately (avoids exp overflow)
    a.fabs_d(1, 10)
    a.ldr_d_lit(2, 500.0)
    a.fcmp_d(1, 2)
    a.b_cond("gt", ".gig_rej")

    a.str_d(10, SP, 96)      # save t
    a.str_d(11, SP, 104)     # save env
    a.fmov_d(0, 10)
    a.bl("fn_exp")
    a.fmov_d(12, 0)          # d12 = exp(t)
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(15, 1, 12)      # d15 = exp(-t)

    # psi(t) = a_c*(t - exp(t) + 1) + b_c*(-t - exp(-t) + 1)
    a.fsub_d(2, 10, 12)
    a.fadd_d(2, 2, 1)
    a.fmul_d(2, 2, 13)
    a.fneg_d(3, 10)
    a.fsub_d(3, 3, 15)
    a.fadd_d(3, 3, 1)
    a.fmadd_d(15, 3, 14, 2)  # d15 = psi(t)

    a.mov(0, 19)
    a.bl("rng_uniform")
    a.bl("fn_log")           # d0 = log(V)
    a.ldr_d(11, SP, 104)     # env
    a.fsub_d(15, 15, 11)     # psi(t) - env
    a.fcmp_d(0, 15)
    a.b_cond("gt", ".gig_rej")

    # Accepted! val = beta * z0 * exp(t)
    a.ldr_d(1, SP, 16)       # z0
    a.ldr_d(2, SP, 24)       # beta
    a.fmul_d(0, 1, 12)
    a.fmul_d(0, 0, 2)
    a.cbz(20, ".gig_ret")
    a.ldr_d_lit(1, 1.0)
    a.fdiv_d(0, 1, 0)

    a.label(".gig_ret")
    a.epilogue(saved_x=(19, 20, 21), saved_d=(8, 9, 10, 11, 12, 13, 14, 15), frame_bytes=FRAME)
