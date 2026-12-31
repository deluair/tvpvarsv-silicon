#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Locate a Python interpreter with numpy, scipy, and pytest
find_python() {
    local candidates=(
        "${TVPVARSV_PYTHON:-}"
        "$ROOT/.venv/bin/python"
        "$HOME/bdpolicylab/.venv/bin/python"
        "$(command -v python3 || true)"
    )
    for py in "${candidates[@]}"; do
        if [[ -n "$py" && -x "$py" ]]; then
            if "$py" -c "import numpy, scipy, pytest" 2>/dev/null; then
                echo "$py"
                return 0
            fi
        fi
    done
    echo "ERROR: Could not find a Python interpreter with numpy, scipy, and pytest." >&2
    return 1
}

PY="$(find_python)"
echo "==> Using Python: $PY ($("$PY" --version))"

echo "==> [1/6] Zero-hosted-CI check"
if [[ -d ".github/workflows" ]] && compgen -G ".github/workflows/*.yml" >/dev/null 2>&1; then
    echo "FAIL: Found hosted GitHub Actions workflow under .github/workflows/" >&2
    exit 1
fi
if [[ -d ".github/workflows" ]] && compgen -G ".github/workflows/*.yaml" >/dev/null 2>&1; then
    echo "FAIL: Found hosted GitHub Actions workflow under .github/workflows/" >&2
    exit 1
fi
echo "    PASS: Zero GitHub Actions workflows present."

echo "==> [2/6] Emit & verify standalone Apple Silicon ARM64+NEON Mach-O executable"
PYTHONPATH="$ROOT" "$PY" -m tvpvarsv_silicon.cli emit
PYTHONPATH="$ROOT" "$PY" -m tvpvarsv_silicon.cli verify-macho

echo "==> [3/6] Compile Clang -O3 C reference (benchmarks/reference.c)"
if [[ "$(uname -m)" == "arm64" ]]; then
    clang -O3 -mcpu=apple-m4 -Wall -Wextra benchmarks/reference.c -o benchmarks/reference_c -lm \
        || clang -O3 -Wall -Wextra benchmarks/reference.c -o benchmarks/reference_c -lm
else
    clang -O3 -Wall -Wextra benchmarks/reference.c -o benchmarks/reference_c -lm
fi
echo "    PASS: benchmarks/reference_c compiled cleanly."

echo "==> [4/6] Run full pytest parity, econometric & mathematical invariant suite"
PYTHONPATH="$ROOT" "$PY" -m pytest -v

echo "==> [5/6] Regenerate same-host 7-run median benchmarks into benchmarks/results.json"
PYTHONPATH="$ROOT" "$PY" benchmarks/bench_all.py

echo "==> [6/6] Verify benchmarks/results.json integrity & parity thresholds"
PYTHONPATH="$ROOT" "$PY" - <<'EOF'
import json
from pathlib import Path

data = json.loads(Path("benchmarks/results.json").read_text())
assert data["runs_per_benchmark"] >= 7
assert data["macho_binary"]["arch_arm64"] is True
assert data["macho_binary"]["codesign_valid"] is True
assert data["macho_binary"]["illegal_instruction_count"] == 0
assert len(data["benchmarks"]) >= 5
for b in data["benchmarks"]:
    tol = 1e-11 if b["name"] in ("band_precision_sampler", "sv_omori10_smoother") else 1e-3
    assert b["max_abs_diff_arm_vs_clang"] < tol, f"ARM vs Clang parity failed on {b['name']}: {b['max_abs_diff_arm_vs_clang']}"
    if b["max_abs_diff_arm_vs_scipy"] is not None:
        assert b["max_abs_diff_arm_vs_scipy"] < tol, f"ARM vs SciPy parity failed on {b['name']}: {b['max_abs_diff_arm_vs_scipy']}"
print("    PASS: All benchmark parity assertions and checksums verified.")
EOF

echo "==> ALL LOCAL VERIFICATION GATES PASSED!"
