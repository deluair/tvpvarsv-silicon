#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.."
export PYTHONPATH="$PWD:$PWD/build/test-deps${PYTHONPATH:+:$PYTHONPATH}"

find_python() {
    local py
    for py in "${TVPVARSV_PYTHON:-}" "$PWD/.venv/bin/python" /tmp/sota-venv/bin/python "$(command -v python3 || true)"; do
        if [[ -x "$py" ]] && "$py" -c 'import numpy, scipy, pytest' 2>/dev/null; then
            echo "$py"
            return
        fi
    done
    echo "Set TVPVARSV_PYTHON to a Python with numpy, scipy and pytest." >&2
    return 1
}
PY="$(find_python)"
echo "Local verification using $PY"
[[ "$(uname -sm)" == "Darwin arm64" ]] || { echo "Full verification requires Apple Silicon macOS." >&2; exit 1; }

shopt -s nullglob
workflows=(.github/workflows/*.yml .github/workflows/*.yaml)
(( ${#workflows[@]} == 0 )) || { echo "Hosted CI is prohibited." >&2; exit 1; }
junk="$(git ls-files -- .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md '*.DONE' 'target/*' '*__pycache__/*' '*.log' '*.dta' '.github/workflows/*.y*ml')"
[[ -z "$junk" ]] || { printf 'Unexpected tracked files\n%s\n' "$junk" >&2; exit 1; }
for name in .status .prompt.txt .runner.sh .run.log .events.jsonl .last.md verify.DONE target/tmp __pycache__/tmp tmp.log tmp.dta; do
    git check-ignore --quiet --no-index "$name"
done
git diff --check
git diff --cached --check

"$PY" - <<'PY'
import gzip
import hashlib
from pathlib import Path
import numpy as np
from tvpvarsv_silicon import load_panel
manifest = Path("data/MANIFEST.md").read_text()
for file, shape in [("fred_kpsw1991.csv",(319,6)),("ff49_daily_2000_2026.csv.gz",(6748,49))]:
    path = Path("data",file)
    raw = path.read_bytes()
    assert len(raw) < 3000000 and hashlib.sha256(raw).hexdigest() in manifest
    panel = load_panel(path)
    assert panel.shape == shape and np.isfinite(panel).all()
    if file.endswith(".gz"):
        assert hashlib.sha256(gzip.decompress(raw)).hexdigest() in manifest
    else:
        np.testing.assert_allclose(np.log(panel[:,:3]),panel[:,3:],atol=2e-14,rtol=0)
PY

"$PY" -m tvpvarsv_silicon.cli emit
clang -O3 -mcpu=native -Wall -Wextra benchmarks/reference.c -o benchmarks/reference_c -lm
"$PY" -m pytest -q -W error
"$PY" benchmarks/bench_all.py
"$PY" - <<'PY'
import hashlib
import json
import statistics
from pathlib import Path
import numpy as np
from tvpvarsv_silicon import load_panel
data = json.loads(Path("benchmarks/results.json").read_text())
assert 7 <= data["runs_per_benchmark"] <= 9
m = data["macho_binary"]
assert m["arch_arm64"] and m["codesign_valid"] and not m["illegal_instruction_count"]
assert all(m["neon_instructions"].values())
assert data["clang_flags"][:2] == ["-O3","-mcpu=native"]
for name, digest in data["input_sha256"].items():
    assert hashlib.sha256(Path("data",name).read_bytes()).hexdigest() == digest
rows = data["benchmarks"]
assert [r["name"] for r in rows] == ["GDP precision","ig","horseshoe","triple_gamma","ssvs","FF49 Omori"]
assert rows[-1]["observations"] == 6748*49
assert [r["name"] for r in data["long_chain_drift"]] == ["horseshoe","triple_gamma","ssvs"]
for row in rows + data["long_chain_drift"]:
    assert row["within_1e_10"] == (max(row["max_abs_error"].values()) <= 1e-10)
    for engine in ("arm64","clang","scipy"):
        samples = row["times_ms"][engine]
        assert len(samples) == data["runs_per_benchmark"] and min(samples) > 0
        assert statistics.median(samples) == row["median_ms"][engine]
        assert len(bytes.fromhex(row["sha256_float64_le"][engine])) == 32
        if engine != "arm64":
            assert row["speedup"][engine] == row["median_ms"][engine]/row["median_ms"]["arm64"]
            assert np.isfinite(row["max_abs_error"][engine])
for row in rows:
    assert row["within_1e_10"], row["name"]
for row in data["long_chain_drift"]:
    print("Extended chain drift", row["name"], row["max_abs_error"])
levels = load_panel("data/fred_kpsw1991.csv",data["series"])
growth = 100*np.log(levels[1:]/levels[:-1])
e = data["empirical"]
for field, check in [("mean",growth.mean(0)),("sample_sd",growth.std(0,ddof=1)),("min",growth.min(0)),("max",growth.max(0))]:
    np.testing.assert_allclose(e[field],check,rtol=0,atol=5e-13)
np.testing.assert_allclose(np.sum(e["fit"]["investment_fevd_h8"],axis=1),1,atol=1e-12,rtol=0)
print("Local verification passed. The 1e-10 gate covers the six matched workloads.")
PY
