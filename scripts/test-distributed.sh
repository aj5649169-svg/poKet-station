#!/usr/bin/env bash
# Real host integration test: single-device baseline versus two RPC workers.
#
# This is a multiprocess host test. Both workers share physical RAM; it proves
# protocol, placement, allocation and compute participation, not pooled phone
# memory or phone performance.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${ROOT}/fixtures/generated/tiny-pocket-f16.gguf"
CTX="${CTX:-64}"
TOKENS="${TOKENS:-8}"
PROMPT="${PROMPT:-hello}"
EVIDENCE="${ROOT}/target/evidence"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh"
fi

"${BIN}" baseline --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --json > "${EVIDENCE}/baseline.json"

"${BIN}" run --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "${BASE_PORT:-50052}" --json \
    > "${EVIDENCE}/distributed.json"

python3 - <<'PY'
import json
import sys

with open("target/evidence/baseline.json", encoding="utf-8") as handle:
    baseline = json.load(handle)
with open("target/evidence/distributed.json", encoding="utf-8") as handle:
    distributed = json.load(handle)

verification = distributed["verification"]
workers = distributed["workers"]
participating = [worker for worker in workers if worker["allocated_bytes"] > 0]
computing = [worker for worker in workers if (worker["graph_compute_messages"] or 0) > 0]

assert verification["distributed_allocation_verified"] is True, verification
assert verification["distributed_compute_verified"] is True, verification
assert len(participating) >= 2, workers
assert len(computing) >= 2, workers
assert baseline["output"]["sha256"] == distributed["output"]["sha256"], (
    baseline["output"]["sha256"],
    distributed["output"]["sha256"],
)
print(f"baseline output sha256: {baseline['output']['sha256']}")
print(f"distributed output sha256: {distributed['output']['sha256']}")
for worker in workers:
    print(
        f"{worker['endpoint']}: allocated={worker['allocated_bytes']} B "
        f"graph_compute={worker['graph_compute_messages']} cpu_ms={worker['cpu_time_ms']}"
    )
print("distributed test: PASS (allocation, compute traces and baseline equality)")
PY

"${BIN}" run --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 3 --base-port "${BASE_PORT:-50060}" --json \
    > "${EVIDENCE}/three.json"

python3 - <<'PY'
import json
with open("target/evidence/three.json", encoding="utf-8") as handle:
    report = json.load(handle)
workers = report["workers"]
assert len([w for w in workers if w["allocated_bytes"] > 0]) >= 3, workers
print("three-worker test: PASS")
PY
