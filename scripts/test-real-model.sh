#!/usr/bin/env bash
# Real-model integration check with a small, public GGUF.
#
# The weights are NOT part of this repository. By default the script downloads
# ggml-org/tiny-llamas stories15M-q4_0.gguf (19,077,344 bytes) into an ignored
# .tools directory and verifies its SHA-256. That artifact derives from
# karpathy/llama2.c's TinyStories models; review its provenance and license
# before redistributing it. This script only tests inference locally.
#
# This remains a multiprocess host test. It proves real-weight loading,
# placement, transport and deterministic output, not phone memory or speed.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${MODEL:-${ROOT}/.tools/models/stories15M-q4_0.gguf}"
MODEL_SHA256="66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739"
MODEL_URL="https://huggingface.co/ggml-org/models-moved/resolve/main/tinyllamas/stories15M-q4_0.gguf"
PROMPT="${PROMPT:-Once upon a time}"
CTX="${CTX:-128}"
TOKENS="${TOKENS:-16}"
BASE_PORT="${BASE_PORT:-51400}"
EVIDENCE="${ROOT}/target/evidence-real"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release --locked --workspace" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    mkdir -p "$(dirname "${MODEL}")"
    echo "downloading ${MODEL_URL}" >&2
    curl -fL --retry 3 --max-time 180 -o "${MODEL}" "${MODEL_URL}"
fi
actual_sha="$(sha256sum "${MODEL}" | cut -d' ' -f1)"
if [[ "${actual_sha}" != "${MODEL_SHA256}" ]]; then
    echo "model sha256 mismatch: expected ${MODEL_SHA256}, got ${actual_sha}" >&2
    exit 1
fi

"${BIN}" baseline --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --timeout 180 --json \
    > "${EVIDENCE}/baseline.json"
"${BIN}" run --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "${BASE_PORT}" --timeout 180 --json \
    > "${EVIDENCE}/direct-2.json"
for workers in 2 3 4; do
    "${BIN}" run --model "${MODEL}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" \
        --spawn-workers "${workers}" --base-port "$((BASE_PORT + workers * 10))" \
        --measure-network --timeout 180 --json \
        > "${EVIDENCE}/measured-${workers}.json"
done
"${BIN}" benchmark --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --runs 3 \
    --spawn-workers 2 --base-port "$((BASE_PORT + 60))" \
    --measure-network --timeout 180 --json \
    > "${EVIDENCE}/benchmark.json"

python3 - "${EVIDENCE}" <<'PY'
import json
import sys

evidence = sys.argv[1]
with open(f"{evidence}/baseline.json", encoding="utf-8") as handle:
    baseline = json.load(handle)
with open(f"{evidence}/direct-2.json", encoding="utf-8") as handle:
    direct = json.load(handle)
with open(f"{evidence}/benchmark.json", encoding="utf-8") as handle:
    benchmark = json.load(handle)
assert baseline["model"]["sha256"] == "66967fbece6dbe97886593fdbb73589584927e29119ec31f08090732d1861739"
assert baseline["model"]["block_count"] == 6
assert baseline["metrics"]["output_tokens"] > 0
assert direct["output"]["sha256"] == baseline["output"]["sha256"], "direct output differs"
assert direct["session_id"] == direct["metrics"]["session_id"]
assert len(direct["session_id"]) == 32
assert direct["network_measurement"] is False

print(f"baseline: {baseline['output']['escaped']!r}")
print(f"baseline ttft={baseline['metrics']['ttft_ms']:.2f} ms decode={baseline['metrics']['decode_tokens_per_second']:.2f} tok/s")
for workers in (2, 3, 4):
    with open(f"{evidence}/measured-{workers}.json", encoding="utf-8") as handle:
        report = json.load(handle)
    assert report["output"]["sha256"] == baseline["output"]["sha256"], f"{workers}-worker output differs"
    assert report["session_id"] == report["metrics"]["session_id"]
    assert len(report["workers"]) == workers
    assert all(worker["allocated_bytes"] > 0 for worker in report["workers"]), report["workers"]
    assert all((worker["graph_compute_messages"] or 0) > 0 for worker in report["workers"]), report["workers"]
    assert all(worker["capability"]["protocol_version"] == "10.0.2" for worker in report["workers"])
    assert all(worker["network"]["tx_bytes"] > 0 and worker["network"]["rx_bytes"] > 0 for worker in report["workers"])
    print(
        f"{workers} workers: ttft={report['metrics']['ttft_ms']:.2f} ms "
        f"decode={report['metrics']['decode_tokens_per_second']:.2f} tok/s "
        f"alloc={[worker['allocated_bytes'] for worker in report['workers']]} "
        f"tx={[worker['network']['tx_bytes'] for worker in report['workers']]}"
    )

assert benchmark["runs"] == 3
assert benchmark["outputs_identical"] is True
assert benchmark["verification"]["status"] == "allocation_and_compute_verified"
print(f"3x median: ttft={benchmark['median_ttft_ms']:.2f} ms decode={benchmark['median_decode_tokens_per_second']:.2f} tok/s")
print("real-model distributed test: PASS (2/3/4 workers, deterministic output, 3x benchmark)")
PY

# Kill a real worker after it has received graph work. The controller must fail
# and must not emit a success report. Manual workers are used so this can be
# observed at the worker rather than through a synthetic executor script.
DISCONNECT_PORT="$((BASE_PORT + 100))"
WORKER_ONE_LOG="${EVIDENCE}/disconnect-worker-1.log"
WORKER_TWO_LOG="${EVIDENCE}/disconnect-worker-2.log"
"${BIN}" worker --bind 127.0.0.1 --port "${DISCONNECT_PORT}" --threads 1 \
    > "${WORKER_ONE_LOG}" 2>&1 &
WORKER_ONE=$!
"${BIN}" worker --bind 127.0.0.1 --port "$((DISCONNECT_PORT + 1))" --threads 1 \
    > "${WORKER_TWO_LOG}" 2>&1 &
WORKER_TWO=$!
cleanup_workers() {
    kill "${WORKER_ONE}" "${WORKER_TWO}" 2>/dev/null || true
    wait "${WORKER_ONE}" "${WORKER_TWO}" 2>/dev/null || true
}
trap cleanup_workers EXIT
sleep 1

"${BIN}" run --model "${MODEL}" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens 64 --timeout 60 \
    --worker "127.0.0.1:${DISCONNECT_PORT}" \
    --worker "127.0.0.1:$((DISCONNECT_PORT + 1))" \
    --allow-unverified-compute --json \
    > "${EVIDENCE}/disconnect.json" 2> "${EVIDENCE}/disconnect.err" &
RUN_PID=$!

reached_compute=0
for _ in $(seq 1 500); do
    if grep -q "GRAPH_COMPUTE" "${WORKER_ONE_LOG}" "${WORKER_TWO_LOG}" 2>/dev/null; then
        reached_compute=1
        break
    fi
    if ! kill -0 "${RUN_PID}" 2>/dev/null; then
        break
    fi
    sleep 0.01
done
if [[ "${reached_compute}" != "1" ]]; then
    kill "${RUN_PID}" 2>/dev/null || true
    wait "${RUN_PID}" 2>/dev/null || true
    echo "disconnect test never observed GRAPH_COMPUTE" >&2
    exit 1
fi

kill "${WORKER_ONE}" 2>/dev/null || true
wait "${WORKER_ONE}" 2>/dev/null || true
set +e
wait "${RUN_PID}"
run_status=$?
set -e
cleanup_workers
trap - EXIT
if [[ "${run_status}" == "0" ]]; then
    echo "inference succeeded after a mid-decode worker disconnect" >&2
    exit 1
fi
if grep -q '"verification"' "${EVIDENCE}/disconnect.json"; then
    echo "disconnect run emitted a success report" >&2
    exit 1
fi
echo "mid-decode worker disconnect: PASS (controller exited ${run_status}, no success report)"

