#!/usr/bin/env bash
# Real host integration test: single-device baseline versus two RPC workers.
#
# This is a multiprocess host test. Both workers share physical RAM; it proves
# protocol, placement, allocation and compute participation, not pooled phone
# memory or phone performance. Both F16 and F32 synthetic fixtures are tested;
# neither fixture is a language model.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
CTX="${CTX:-64}"
TOKENS="${TOKENS:-8}"
PROMPT="${PROMPT:-hello}"
BASE_PORT="${BASE_PORT:-50052}"
EVIDENCE="${ROOT}/target/evidence"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi

for precision in f16 f32; do
    if [[ ! -f "${ROOT}/fixtures/generated/tiny-pocket-${precision}.gguf" ]]; then
        "${ROOT}/scripts/gen-fixture.sh" --precision "${precision}"
    fi
done

run_precision() {
    local precision="$1"
    local model="${ROOT}/fixtures/generated/tiny-pocket-${precision}.gguf"
    local port="$2"

    "${BIN}" baseline --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" --json \
        > "${EVIDENCE}/baseline-${precision}.json"

    "${BIN}" run --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" \
        --spawn-workers 2 --base-port "${port}" --json \
        > "${EVIDENCE}/direct-${precision}.json"

    "${BIN}" run --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" \
        --spawn-workers 2 --base-port "$((port + 5))" --measure-network --json \
        > "${EVIDENCE}/distributed-${precision}.json"

    "${BIN}" run --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" \
        --spawn-workers 3 --base-port "$((port + 30))" --measure-network --json \
        > "${EVIDENCE}/three-${precision}.json"

    "${BIN}" run --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" \
        --spawn-workers 4 --base-port "$((port + 50))" --measure-network --json \
        > "${EVIDENCE}/four-${precision}.json"

    "${BIN}" benchmark --model "${model}" --prompt "${PROMPT}" \
        --ctx "${CTX}" --max-tokens "${TOKENS}" --runs 3 \
        --spawn-workers 2 --base-port "$((port + 10))" --measure-network --json \
        > "${EVIDENCE}/benchmark-${precision}.json"

    python3 - "${precision}" "${EVIDENCE}" <<'PY'
import json
import sys

precision, evidence = sys.argv[1], sys.argv[2]
with open(f"{evidence}/baseline-{precision}.json", encoding="utf-8") as handle:
    baseline = json.load(handle)
with open(f"{evidence}/direct-{precision}.json", encoding="utf-8") as handle:
    direct = json.load(handle)
with open(f"{evidence}/distributed-{precision}.json", encoding="utf-8") as handle:
    distributed = json.load(handle)
with open(f"{evidence}/three-{precision}.json", encoding="utf-8") as handle:
    three = json.load(handle)
with open(f"{evidence}/four-{precision}.json", encoding="utf-8") as handle:
    four = json.load(handle)
with open(f"{evidence}/benchmark-{precision}.json", encoding="utf-8") as handle:
    benchmark = json.load(handle)

verification = distributed["verification"]
workers = distributed["workers"]
participating = [worker for worker in workers if worker["allocated_bytes"] > 0]
computing = [worker for worker in workers if (worker["graph_compute_messages"] or 0) > 0]

assert verification["distributed_allocation_verified"] is True, verification
assert verification["distributed_compute_verified"] is True, verification
assert len(distributed["session_id"]) == 32, distributed["session_id"]
assert distributed["metrics"]["session_id"] == distributed["session_id"], distributed
assert distributed["controller_start_ticks"], distributed
assert all(len(report["session_id"]) == 32 for report in (baseline, direct, distributed, three, four)), "session ids"
for report in (direct, distributed, three, four):
    for worker in report["workers"]:
        capability = worker["capability"]
        assert capability is not None, worker
        assert capability["protocol_version"] == "10.0.2", capability
        assert capability["device_count"] >= 1, capability
        assert capability["devices"], capability
        assert all(device["total_bytes"] >= device["free_bytes"] for device in capability["devices"]), capability
assert len(participating) >= 2, workers
assert len(computing) >= 2, workers
assert all(worker["rss_bytes"] and worker["rss_bytes"] > 0 for worker in workers), workers
assert len(distributed["requested_tensor_split"]) == 2, distributed["requested_tensor_split"]
assert distributed["controller_rss_bytes"] and distributed["controller_rss_bytes"] > 0, distributed
assert baseline["output"]["sha256"] == distributed["output"]["sha256"], (
    baseline["output"]["sha256"],
    distributed["output"]["sha256"],
)
assert baseline["output"]["sha256"] == direct["output"]["sha256"], direct
assert distributed["network_measurement"] is True, distributed
assert direct["network_measurement"] is False, direct
for report in (distributed, three, four):
    assert report["network_measurement"] is True, report
    for worker in report["workers"]:
        network = worker["network"]
        assert network is not None, worker
        assert network["tx_bytes"] > 0 and network["rx_bytes"] > 0, network
        names = [phase["phase"] for phase in network["phases"]]
        assert names == ["rpc_ready", "model_loaded", "context_ready", "prefill_done", "decode_done"], names
        assert sum(phase["tx_bytes"] for phase in network["phases"]) <= network["tx_bytes"], network
        assert sum(phase["rx_bytes"] for phase in network["phases"]) <= network["rx_bytes"], network
        model_phase = network["phases"][1]
        prefill_phase = network["phases"][3]
        decode_phase = network["phases"][4]
        assert model_phase["tx_bytes"] > 0, model_phase
        assert prefill_phase["tx_bytes"] > 0, prefill_phase
        assert decode_phase["tx_bytes"] > 0, decode_phase
        assert network["rpc_setup_ms"] is not None, network
assert three["output"]["sha256"] == baseline["output"]["sha256"], three
assert len([w for w in three["workers"] if w["allocated_bytes"] > 0]) >= 3, three["workers"]
assert len([w for w in three["workers"] if (w["graph_compute_messages"] or 0) > 0]) >= 3, three["workers"]
assert four["output"]["sha256"] == baseline["output"]["sha256"], four
assert len([w for w in four["workers"] if w["allocated_bytes"] > 0]) >= 4, four["workers"]
assert len([w for w in four["workers"] if (w["graph_compute_messages"] or 0) > 0]) >= 4, four["workers"]
assert benchmark["runs"] == 3, benchmark
assert benchmark["outputs_identical"] is True, benchmark
assert benchmark["verification"]["status"] == "allocation_and_compute_verified", benchmark

print(f"{precision}: baseline sha256 {baseline['output']['sha256']}")
print(f"{precision}: distributed sha256 {distributed['output']['sha256']}")
print(
    f"{precision}: direct ttft={direct['metrics']['ttft_ms']:.2f} ms "
    f"decode={direct['metrics']['decode_tokens_per_second']:.2f} tok/s; "
    f"instrumented ttft={distributed['metrics']['ttft_ms']:.2f} ms "
    f"decode={distributed['metrics']['decode_tokens_per_second']:.2f} tok/s"
)
for worker in workers:
    network = worker["network"]
    print(
        f"{precision}: {worker['endpoint']} allocated={worker['allocated_bytes']} B "
        f"graph_compute={worker['graph_compute_messages']} cpu_ms={worker['cpu_time_ms']} "
        f"tx={network['tx_bytes']} B rx={network['rx_bytes']} B "
        f"rpc_setup={network['rpc_setup_ms']:.2f} ms"
    )
    for phase in network["phases"]:
        print(
            f"  {phase['phase']}: {phase['duration_ms']:.2f} ms "
            f"tx={phase['tx_bytes']} B rx={phase['rx_bytes']} B"
        )
print(f"{precision}: two-, three- and four-worker network measurement and 3x benchmark: PASS")
PY
}

run_precision f16 "${BASE_PORT}"
run_precision f32 "$((BASE_PORT + 40))"

# Status must verify the pinned RPC protocol and report device capacity without
# loading a model. A closed port must fail, not print a successful capability.
STATUS_PORT=59995
CACHE_ROOT="${EVIDENCE}/cache-root"
rm -rf "${CACHE_ROOT}"
mkdir -p "${CACHE_ROOT}/rpc"
chmod 700 "${CACHE_ROOT}"
dd if=/dev/zero of="${CACHE_ROOT}/rpc/0123456789abcdef" bs=1024 count=4 status=none
printf 'keep' > "${CACHE_ROOT}/rpc/notes.txt"
"${BIN}" worker --bind 127.0.0.1 --port "${STATUS_PORT}" --threads 1 \
    --cache-dir "${CACHE_ROOT}" --cache-max-bytes 1KiB \
    > "${EVIDENCE}/status-worker.log" 2>&1 &
STATUS_PID=$!
cleanup_status() {
    kill "${STATUS_PID}" 2>/dev/null || true
    wait "${STATUS_PID}" 2>/dev/null || true
}
trap cleanup_status EXIT
sleep 1
if [[ ! -d "${CACHE_ROOT}/rpc" ]]; then
    echo "worker did not create the upstream cache subdirectory" >&2
    exit 1
fi
if [[ -e "${CACHE_ROOT}/rpc/0123456789abcdef" ]]; then
    echo "worker cache preflight did not prune the oversized cache file" >&2
    exit 1
fi
if [[ ! -f "${CACHE_ROOT}/rpc/notes.txt" ]]; then
    echo "worker cache preflight removed an unrecognized entry" >&2
    exit 1
fi
if ! tr '\0' '\n' < "/proc/${STATUS_PID}/environ" | grep -Fxq "LLAMA_CACHE=${CACHE_ROOT}"; then
    echo "worker did not export LLAMA_CACHE" >&2
    exit 1
fi
if tr '\0' '\n' < "/proc/${STATUS_PID}/cmdline" | grep -Fxq "${CACHE_ROOT}"; then
    echo "cache path was passed as a positional argv argument" >&2
    exit 1
fi
"${BIN}" status --worker "127.0.0.1:${STATUS_PORT}" --json \
    > "${EVIDENCE}/status.json"
python3 - "${EVIDENCE}/status.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as handle:
    results = json.load(handle)
assert len(results) == 1, results
result = results[0]
assert result["tcp_reachable"] is True, result
assert result["protocol_verified"] is True, result
assert result["inference_checked"] is False, result
capability = result["capability"]
assert capability["protocol_version"] == "10.0.2", capability
assert capability["device_count"] >= 1, capability
assert capability["devices"], capability
assert all(device["total_bytes"] >= device["free_bytes"] for device in capability["devices"]), capability
print("worker status capability probe: PASS")
PY
cleanup_status
trap - EXIT

if "${BIN}" status --worker 127.0.0.1:59997 --timeout-ms 200 \
    > "${EVIDENCE}/status-unreachable.log" 2>&1; then
    echo "unreachable worker status unexpectedly succeeded" >&2
    exit 1
fi
echo "unreachable worker status failure path: PASS"

# A worker that disappears before inference must fail, not produce a report.
if "${BIN}" run --model "${ROOT}/fixtures/generated/tiny-pocket-f16.gguf" \
    --prompt "${PROMPT}" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --worker 127.0.0.1:59998 --worker 127.0.0.1:59999 \
    --allow-unverified-compute --timeout 15 \
    > "${EVIDENCE}/unreachable-worker.log" 2>&1; then
    echo "unreachable-worker test unexpectedly succeeded" >&2
    exit 1
fi
if grep -q "allocation_and_compute_verified" "${EVIDENCE}/unreachable-worker.log"; then
    echo "unreachable-worker test emitted a success report" >&2
    exit 1
fi
echo "unreachable-worker failure path: PASS"

# A malformed model must be rejected before any backend launch.
head -c 128 "${ROOT}/fixtures/generated/tiny-pocket-f16.gguf" > "${EVIDENCE}/truncated.gguf"
if "${BIN}" baseline --model "${EVIDENCE}/truncated.gguf" --prompt "${PROMPT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    > "${EVIDENCE}/malformed-gguf.log" 2>&1; then
    echo "malformed GGUF test unexpectedly succeeded" >&2
    exit 1
fi
if grep -q "output (escaped)" "${EVIDENCE}/malformed-gguf.log"; then
    echo "malformed GGUF test emitted inference output" >&2
    exit 1
fi
echo "malformed GGUF rejection: PASS"

# Insufficient worker memory must produce a planning error, never a run.
if "${BIN}" plan --model "${ROOT}/fixtures/generated/tiny-pocket-f16.gguf" \
    --ctx "${CTX}" --worker 127.0.0.1:59990=1MiB --worker 127.0.0.1:59991=1MiB \
    > "${EVIDENCE}/insufficient-memory.log" 2>&1; then
    echo "insufficient-memory plan unexpectedly succeeded" >&2
    exit 1
fi
echo "insufficient-memory rejection: PASS"

# --------------------------------------------------------------- Gate B/C/D
echo "--- Gate C/D: admission, private per-worker cache, session journal ---"
CACHE_ROOT="${EVIDENCE}/cache-root"
SESSION_DIR="${EVIDENCE}/sessions"
rm -rf "${CACHE_ROOT}" "${SESSION_DIR}"
mkdir -p "${CACHE_ROOT}"
chmod 700 "${CACHE_ROOT}"

"${BIN}" run --model "${ROOT}/fixtures/generated/tiny-pocket-f16.gguf" \
    --prompt "${PROMPT}" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 90))" \
    --cache-dir "${CACHE_ROOT}" --session-dir "${SESSION_DIR}" \
    --worker-logs "${EVIDENCE}/gate-cd-logs" --json \
    > "${EVIDENCE}/gate-cd-run.json"

python3 - "${EVIDENCE}/gate-cd-run.json" <<'PYCHECK'
import json, sys
report = json.load(open(sys.argv[1]))
admission = report["admission"]
assert admission["enforced"] is True, "admission must be enforced by default"
assert admission["workers"], "admission must describe every worker"
for worker in admission["workers"]:
    assert worker["fits"], f"worker {worker['endpoint']} did not fit"
for worker in report["workers"]:
    assert worker["planned_bytes"], "planned bytes missing"
    assert worker["allocated_bytes"] > 0, "allocated bytes missing"
    assert worker["cache_root"], "per-worker cache root missing"
print("admission and effective allocation: PASS")
PYCHECK

test "$(stat -c '%a' "${CACHE_ROOT}")" = "700"
for dir in "${CACHE_ROOT}/worker-0" "${CACHE_ROOT}/worker-1"; do
    test -d "${dir}" || { echo "missing worker cache ${dir}" >&2; exit 1; }
    test "$(stat -c '%a' "${dir}")" = "700"
done
test "$(stat -c '%a' "${SESSION_DIR}")" = "700"
SESSION_ID="$(python3 -c 'import json,sys;print(json.load(open(sys.argv[1]))["session_id"])' "${EVIDENCE}/gate-cd-run.json")"
test -f "${SESSION_DIR}/${SESSION_ID}.json"
test "$(stat -c '%a' "${SESSION_DIR}/${SESSION_ID}.json")" = "600"
"${BIN}" sessions list --dir "${SESSION_DIR}" | grep -q "${SESSION_ID}"
if "${BIN}" sessions clean-cache --dir "${SESSION_DIR}" "${SESSION_ID}" > /dev/null 2>&1; then
    echo "clean-cache accepted a completed session" >&2
    exit 1
fi
echo "private per-worker cache and session journal: PASS"

echo "--- Gate B: pinned SSH tunnel refusal paths (no sshd required) ---"
if command -v ssh-keygen > /dev/null 2>&1; then
    SSH_DIR="${EVIDENCE}/ssh"
    rm -rf "${SSH_DIR}"
    mkdir -p "${SSH_DIR}"
    chmod 700 "${SSH_DIR}"
    ssh-keygen -q -t ed25519 -N "" -C pocketstation-test -f "${SSH_DIR}/host"
    printf '[127.0.0.1]:65022 %s\n' "$(cat "${SSH_DIR}/host.pub")" > "${SSH_DIR}/known_hosts"
    chmod 600 "${SSH_DIR}/known_hosts"
    if "${BIN}" tunnel --ssh nobody@127.0.0.1:65022 \
        --ssh-host-key SHA256:AAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAAA \
        --known-hosts "${SSH_DIR}/known_hosts" --probe-only \
        > "${EVIDENCE}/tunnel-wrong-key.log" 2>&1; then
        echo "tunnel accepted a host key that does not match the pin" >&2
        exit 1
    fi
    grep -q "does not match the pinned fingerprint" "${EVIDENCE}/tunnel-wrong-key.log"
    if "${BIN}" tunnel --ssh nobody@127.0.0.1:65022 \
        --known-hosts "${SSH_DIR}/known_hosts" --probe-only \
        > "${EVIDENCE}/tunnel-missing-pin.log" 2>&1; then
        echo "tunnel accepted a target without a pinned fingerprint" >&2
        exit 1
    fi
    echo "pinned host key enforcement: PASS (a successful tunnel is NOT RUN: no sshd here)"
else
    echo "pinned host key enforcement: SKIPPED (ssh-keygen unavailable)"
fi

echo "distributed test: PASS (F16 + F32, 2/3/4 workers, repeated runs, failure paths, admission, cache/journal, host-key pinning)"
