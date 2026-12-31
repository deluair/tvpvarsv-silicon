"""Exact econometric constants and binary protocol definitions for tvpvarsv-silicon."""

from __future__ import annotations

import math

# Binary protocol magic and operation codes for the standalone ARM64+NEON Mach-O kernel
PROTOCOL_MAGIC = 0x54565056  # "TVPV"
PROTOCOL_VERSION = 1

OP_MATH_SELFTEST = 1
OP_BAND_PRECISION_SAMPLE = 2
OP_SV_OMORI_SMOOTH = 3
OP_TVPVAR_FIT = 4

# Shrinkage prior codes (must match kernel_emitter.py and benchmarks/reference.c)
SHRINKAGE_IG = 0
SHRINKAGE_HORSESHOE = 1
SHRINKAGE_TRIPLE_GAMMA = 2
SHRINKAGE_SSVS = 3

SHRINKAGE_NAME_TO_CODE = {
    "ig": SHRINKAGE_IG,
    "horseshoe": SHRINKAGE_HORSESHOE,
    "triple_gamma": SHRINKAGE_TRIPLE_GAMMA,
    "ssvs": SHRINKAGE_SSVS,
}
SHRINKAGE_CODE_TO_NAME = {v: k for k, v in SHRINKAGE_NAME_TO_CODE.items()}

# Auxiliary mixture codes for stochastic volatility
SV_MIX_OMORI10 = 0
SV_MIX_KSC7 = 1

SV_MIX_NAME_TO_CODE = {
    "omori10": SV_MIX_OMORI10,
    "ksc7": SV_MIX_KSC7,
}

# Offset c_bar for y*_t = log(u_t^2 + c_bar) (Omori et al. 2007; Primiceri 2005)
SV_OFFSET = 1e-4

# Exact Omori, Chib, Shephard & Nakajima (2007), Table 1 (Journal of Econometrics 140(2): 425-449)
# Approximates log(eps^2) where eps ~ N(0, 1).
OMORI10_P = (
    0.00609,
    0.04775,
    0.13057,
    0.20674,
    0.22715,
    0.18842,
    0.12047,
    0.05591,
    0.01575,
    0.00115,
)
OMORI10_M = (
    1.92677,
    1.34744,
    0.73504,
    0.02266,
    -0.85173,
    -1.97278,
    -3.46788,
    -5.55246,
    -8.68384,
    -14.65000,
)
OMORI10_V = (
    0.11265,
    0.17788,
    0.26768,
    0.40611,
    0.62699,
    0.98583,
    1.57469,
    2.54498,
    4.16591,
    7.33342,
)

# Exact Kim, Shephard & Chib (1998), Table 4 (Review of Economic Studies 65(3): 361-393)
# Unshifted means (m_paper - 1.2704) so E[log(eps^2)] matches -1.270363 directly.
KSC7_P = (
    0.00730,
    0.10556,
    0.00002,
    0.04395,
    0.34001,
    0.24566,
    0.25750,
)
KSC7_M = (
    -10.12999 - 1.2704,
    -3.97281 - 1.2704,
    -8.56686 - 1.2704,
    2.77786 - 1.2704,
    0.61942 - 1.2704,
    1.79518 - 1.2704,
    -1.08819 - 1.2704,
)
KSC7_V = (
    5.79596,
    2.61369,
    5.17950,
    0.16735,
    0.64009,
    0.34023,
    1.26261,
)

# Precomputed log(p_k) - 0.5 * log(v_k) and 1 / v_k for fast log-weight evaluation
OMORI10_LOG_CONST = tuple(
    math.log(p) - 0.5 * math.log(v) for p, v in zip(OMORI10_P, OMORI10_V)
)
OMORI10_INV_V = tuple(1.0 / v for v in OMORI10_V)

KSC7_LOG_CONST = tuple(
    math.log(p) - 0.5 * math.log(v) for p, v in zip(KSC7_P, KSC7_V)
)
KSC7_INV_V = tuple(1.0 / v for v in KSC7_V)
