#!/usr/bin/env bash
# Adaptive placement: derive the tensor split from probed worker capacity and
# exercise the deterministic constrained-budget seam.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${ROOT}/fixtures/generated/tiny-pocket-f32.gguf"
CTX="${CTX:-64}"
TOKENS="${TOKENS:-4}"
BASE_PORT="${BASE_PORT:-50092}"
EVIDENCE="${ROOT}/target/evidence/placement"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh" --precision f32
fi

echo "== auto placement from probed capacity =="
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "${BASE_PORT}" --auto-plan --json \
    > "${EVIDENCE}/auto.json"

"${BIN}" resident --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 4))" --auto-plan --json \
    > "${EVIDENCE}/auto-resident.json"

python3 - "${EVIDENCE}" <<'PYPLACE'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
report = json.loads((evidence / "auto.json").read_text())
resident = json.loads((evidence / "auto-resident.json").read_text())
for name, split in (
    ("run", report["requested_tensor_split"]),
    ("resident", resident["requested_tensor_split"]),
):
    assert len(split) == 2, f"{name}: expected a two-worker split, got {split}"
    assert all(weight > 0 for weight in split), f"{name}: non-positive weight {split}"
    assert abs(sum(split) - 2.0) < 1e-3, f"{name}: split not normalised {split}"
assert report["verification"]["distributed_allocation_verified"]
assert resident["verification"]["distributed_allocation_verified"]
for worker in report["workers"] + resident["workers"]:
    assert worker["allocated_bytes"] > 0, f"{worker['endpoint']} reported no allocation"
print("auto placement: PASS")
print(f"  run split      {report['requested_tensor_split']}")
print(f"  resident split {resident['requested_tensor_split']}")
PYPLACE

echo "== constrained budget seam rejects deterministically =="
set +e
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 8))" --auto-plan \
    --assume-free-bytes 1M --json > "${EVIDENCE}/cap.stdout" 2> "${EVIDENCE}/cap.stderr"
cap_status=$?
set -e
if [[ "${cap_status}" -eq 0 ]]; then
    echo "a 1 MiB budget was admitted; the seam did not bound the shard" >&2
    exit 1
fi
grep -Eqi "admission rejected|auto placement failed" "${EVIDENCE}/cap.stderr" || {
    echo "constrained budget did not fail through placement or admission" >&2
    cat "${EVIDENCE}/cap.stderr" >&2
    exit 1
}
echo "constrained budget rejection: PASS (exit ${cap_status})"

# The same seam with an operator split must reach admission, not auto placement.
set +e
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 10))" --tensor-split 1,1 \
    --assume-free-bytes 1M --json > "${EVIDENCE}/cap-explicit.stdout" 2> "${EVIDENCE}/cap-explicit.stderr"
explicit_status=$?
set -e
if [[ "${explicit_status}" -eq 0 ]] || ! grep -qi "admission rejected" "${EVIDENCE}/cap-explicit.stderr"; then
    echo "explicit split with a constrained budget did not fail through admission" >&2
    cat "${EVIDENCE}/cap-explicit.stderr" >&2
    exit 1
fi
echo "constrained budget admission: PASS (exit ${explicit_status})"

echo "== conflicting placement inputs are refused =="
set +e
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 12))" --auto-plan --tensor-split 1,1 \
    > "${EVIDENCE}/conflict.stdout" 2> "${EVIDENCE}/conflict.stderr"
conflict_status=$?
set -e
if [[ "${conflict_status}" -ne 2 ]]; then
    echo "--auto-plan with --tensor-split exited ${conflict_status}, expected 2" >&2
    cat "${EVIDENCE}/conflict.stderr" >&2
    exit 1
fi
echo "conflicting placement inputs: PASS (exit ${conflict_status})"

echo "placement test: PASS (auto split, constrained-budget seam, input conflict)"
