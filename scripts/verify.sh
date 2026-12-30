#!/usr/bin/env bash
# Keep Python assertions active even when the caller enables optimization.
unset PYTHONOPTIMIZE
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

# Select Python 3 interpreter that has numpy/scipy/matplotlib
PYTHON="${PYTHON:-}"
if [ -z "$PYTHON" ]; then
    for cand in /usr/local/bin/python3 python3; do
        if command -v "$cand" >/dev/null 2>&1 && "$cand" -c "import numpy, scipy, matplotlib" >/dev/null 2>&1; then
            PYTHON="$cand"
            break
        fi
    done
fi
if [ -z "$PYTHON" ]; then
    echo "FAIL: no python3 interpreter with numpy/scipy/matplotlib found" >&2
    exit 1
fi
echo "[verify] Using Python: $PYTHON ($($PYTHON --version))"

echo "[verify 1/8] Checking zero .github/workflows and repo hygiene..."
if [ -d ".github/workflows" ]; then
    echo "FAIL: .github/workflows directory must not exist" >&2
    exit 1
fi
# Ensure no personal emails, private machine names, or dotfiles paths leaked into tracked/source files
if grep -rnE --exclude="verify.sh" "deluairbb@|gmail\.com|/Users/|/home/|dotfiles|dulalm5|\bmm4\b|\bms5\b|agentbox" \
    README.md scripts silicon baselines tests pyproject.toml 2>/dev/null; then
    echo "FAIL: private path, email, or host reference detected!" >&2
    exit 1
fi
echo "  PASS: repo hygiene clean"

echo "[verify 2/8] Rebuilding and verifying pinned FDIC Q3 2026 + Fed GSW data manifest..."
"$PYTHON" scripts/fetch_data.py --build-input
"$PYTHON" scripts/fetch_data.py --verify

echo "[verify 3/8] Building raw Apple Silicon ARM64+NEON Mach-O kernel (dist/irrbb_arm64)..."
"$PYTHON" silicon/build_irrbb.py

echo "[verify 4/8] Binary size, nm -u, codesign -vvv, and otool -tvj gates..."
BIN_SIZE=$(stat -f%z dist/irrbb_arm64)
if [ "$BIN_SIZE" -gt 65536 ]; then
    echo "FAIL: dist/irrbb_arm64 exceeds 65,536 B ($BIN_SIZE B)" >&2
    exit 1
fi
NM_OUT=$(nm -u dist/irrbb_arm64 2>&1)
NM_RC=$?
if [ "$NM_RC" -ne 0 ]; then
    echo "FAIL: nm -u returned $NM_RC" >&2
    exit 1
fi
if echo "$NM_OUT" | grep -v "no symbols" | grep -q "[^[:space:]]"; then
    echo "FAIL: dist/irrbb_arm64 has undefined symbols: $NM_OUT" >&2
    exit 1
fi
codesign -vvv dist/irrbb_arm64
echo "  PASS: dist/irrbb_arm64=${BIN_SIZE} B, nm -u empty, codesign valid"

echo "[verify 5/8] Compiling matched NEON-C and Scalar-C baselines (-O3 -mcpu=native)..."
mkdir -p build
clang -O3 -mcpu=native -fno-tree-vectorize -fno-slp-vectorize -Wall -Wextra -Werror baselines/c/irrbb_c.c -lm -o build/irrbb_c_scalar
clang -O3 -mcpu=native -Wall -Wextra -Werror baselines/c/irrbb_c_simd.c -lm -o build/irrbb_c_simd
echo "  PASS: C baselines compiled cleanly (-O3 -mcpu=native -Wall -Wextra -Werror)"

echo "[verify 6/8] Running full test suite (parity <1e-12, otool audit, Taylor check, exact exit codes)..."
"$PYTHON" tests/test_irrbb.py

echo "[verify 7/8] Verifying benchmark receipts and visual assets exist and match binary SHA-256..."
"$PYTHON" - <<'PY'
import hashlib, json, pathlib
b = json.loads(pathlib.Path("data/benchmark_results.json").read_text())
actual_sha = hashlib.sha256(pathlib.Path("dist/irrbb_arm64").read_bytes()).hexdigest()
pinned_sha = b["binary_receipts"]["arm64_neon"]["sha256"]
assert actual_sha == pinned_sha, f"Binary SHA mismatch vs benchmark_results.json: {actual_sha} != {pinned_sha}"
assert pathlib.Path("assets/irrbb_benchmark.png").stat().st_size > 50000
assert pathlib.Path("assets/header.jpg").stat().st_size > 20000
print(f"  PASS: benchmark_results.json matches dist/irrbb_arm64 sha256={actual_sha[:16]}... and assets present")
PY

echo "[verify 8/8] Verifying git author configuration..."
GIT_EMAIL=$(git config user.email || true)
if [ "$GIT_EMAIL" != "deluair@users.noreply.github.com" ]; then
    echo "FAIL: git user.email must be deluair@users.noreply.github.com (got: $GIT_EMAIL)" >&2
    exit 1
fi
echo "  PASS: git user.email=$GIT_EMAIL"

echo ""
echo "============================================================"
echo "ALL 8 VERIFICATION GATES PASSED 100%!"
echo "============================================================"
