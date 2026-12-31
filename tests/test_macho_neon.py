"""Tests for standalone Apple Silicon ARM64+NEON Mach-O emission, codesign, and math primitives."""

from __future__ import annotations

import platform
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from tvpvarsv_silicon.constants import OP_MATH_SELFTEST, PROTOCOL_MAGIC, PROTOCOL_VERSION
from tvpvarsv_silicon.native import ensure_binary, inspect_macho, run_math_selftest_native
from tvpvarsv_silicon.reference import Xoshiro256SS

pytestmark = pytest.mark.skipif(
    not (platform.system() == "Darwin" and platform.machine() == "arm64"),
    reason="Apple Silicon ARM64 Mach-O tests require macOS arm64",
)


def test_macho_headers_codesign_and_real_neon_instructions() -> None:
    bin_path = ensure_binary(rebuild=True)
    info = inspect_macho(bin_path)
    assert info["arch_arm64"] is True
    assert info["codesign_valid"] is True
    assert info["illegal_instruction_count"] == 0
    # Zero third-party runtime dependencies (only macOS kernel-required libSystem)
    for dep in info["dylibs"]:
        assert dep == "/usr/lib/libSystem.B.dylib"
    neon = info["neon_instructions"]
    for mnem in ("fmla.2d", "fmls.2d", "fadd.2d", "fmul.2d", "ld1", "st1", "dup.2d", "faddp"):
        assert neon[mnem] >= 1, f"Missing real NEON instruction: {mnem}"


def test_math_exp_log_and_prng_parity_with_python_and_c() -> None:
    exp_in = np.array(
        [-650.0, -100.0, -12.3, -1.5, -0.34, 0.0, 0.34, 1.0, 5.5, 50.0, 500.0],
        dtype=np.float64,
    )
    log_in = np.array(
        [1e-200, 1e-30, 1e-5, 0.25, 0.70710678118, 1.0, 1.41421356237, 2.71828182845, 42.0, 1e80],
        dtype=np.float64,
    )
    n_rng = 500
    seed = 20261230
    res = run_math_selftest_native(
        exp_in, log_in, n_rng=n_rng, seed=seed,
        gamma_shape=0.75, gamma_rate=1.3, gig_p=-0.5, gig_a=0.4, gig_b=2.5,
    )

    # FP64 exp/log accuracy < 1e-14 relative error
    exp_ref = np.exp(exp_in)
    log_ref = np.log(log_in)
    assert np.max(np.abs(res["exp"] - exp_ref) / np.maximum(exp_ref, 1e-300)) < 1e-14
    assert np.max(np.abs(res["log"] - log_ref) / np.maximum(np.abs(log_ref), 1.0)) < 1e-14

    # Exact bit/ULP parity with Python Xoshiro256SS
    rng = Xoshiro256SS(seed)
    u_ref = np.array([rng.uniform() for _ in range(n_rng)])
    z_ref = np.array([rng.normal() for _ in range(n_rng)])
    g_ref = np.array([rng.gamma(0.75, 1.3) for _ in range(n_rng)])
    gig_ref = np.array([rng.gig(-0.5, 0.4, 2.5) for _ in range(n_rng)])

    np.testing.assert_array_equal(res["uniform"], u_ref)
    np.testing.assert_allclose(res["normal"], z_ref, rtol=1e-13, atol=1e-13)
    np.testing.assert_allclose(res["gamma"], g_ref, rtol=1e-12, atol=1e-12)
    np.testing.assert_allclose(res["gig"], gig_ref, rtol=1e-11, atol=1e-11)

    # Also verify against compiled Clang -O3 C reference if present
    c_bin = Path(__file__).resolve().parent.parent / "benchmarks" / "reference_c"
    if c_bin.exists():
        payload = (
            struct.pack("<IIII", PROTOCOL_MAGIC, PROTOCOL_VERSION, OP_MATH_SELFTEST, 0)
            + struct.pack("<QQQQ", len(exp_in), len(log_in), n_rng, seed)
            + exp_in.tobytes() + log_in.tobytes()
            + struct.pack("<ddddd", 0.75, 1.3, -0.5, 0.4, 2.5)
        )
        c_out = np.frombuffer(
            subprocess.run([str(c_bin)], check=True, input=payload, capture_output=True).stdout,
            dtype=np.float64,
        )
        arm_all = np.concatenate(
            [res["exp"], res["log"], res["uniform"], res["normal"], res["gamma"], res["gig"]]
        )
        np.testing.assert_allclose(arm_all, c_out, rtol=1e-11, atol=1e-11)
