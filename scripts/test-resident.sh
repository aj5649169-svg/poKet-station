#!/usr/bin/env bash
# Resident lifecycle test: one executor process serves several independent
# requests without reloading weights.
#
# This is a multiprocess host test. Both workers share physical RAM; it proves
# protocol framing, one-time model load, per-request KV reset, output parity
# with the one-shot path, worker-loss rejection and cleanup. It is not pooled
# phone memory and it is not a device result.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${MODEL:-${ROOT}/fixtures/generated/tiny-pocket-f32.gguf}"
PROMPT_A="${PROMPT_A:-Once upon a time}"
PROMPT_B="${PROMPT_B:-The little robot}"
CTX="${CTX:-64}"
TOKENS="${TOKENS:-8}"
# Below the usual Linux ephemeral range (32768-60999) so a client socket in
# TIME_WAIT cannot collide with a worker's listener.
BASE_PORT="${BASE_PORT:-15072}"
EVIDENCE="${ROOT}/target/evidence/resident"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh" --precision f32
fi

echo "== resident session: three requests, one model load =="
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "${BASE_PORT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --prompt "${PROMPT_A}" --prompt "${PROMPT_B}" --prompt "${PROMPT_A}" \
    --measure-network --json \
    --session-dir "${EVIDENCE}/sessions" --cache-dir "${EVIDENCE}/cache" \
    --worker-logs "${EVIDENCE}/logs" > "${EVIDENCE}/resident.json"

"${BIN}" run --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 8))" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --prompt "${PROMPT_A}" --json \
    > "${EVIDENCE}/oneshot.json"

python3 - "${EVIDENCE}" <<'PYCHECK'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
resident = json.loads((evidence / "resident.json").read_text())
oneshot = json.loads((evidence / "oneshot.json").read_text())

requests = resident["requests"]
assert len(requests) == 3, f"expected 3 requests, got {len(requests)}"
assert resident["resident"]["model_bytes"] > 0, "no model identity in READY"
assert resident["resident"]["protocol"] == 2
assert resident["verification"]["distributed_allocation_verified"]
assert resident["verification"]["distributed_compute_verified"]

# KV independence: the same prompt after a different one must reproduce bytes.
assert requests[0]["output_sha256"] == requests[2]["output_sha256"], (
    "repeated prompt produced different output; KV state may have leaked"
)
assert requests[0]["output_sha256"] != requests[1]["output_sha256"], (
    "different prompts produced identical output; check prompt delivery"
)

# Parity with the one-shot path. The one-shot CLI appends one newline to
# stdout; the resident session reports the model output alone.
oneshot_output = oneshot["output"]["escaped"]
if oneshot_output.endswith("\\n"):
    oneshot_output = oneshot_output[: -len("\\n")]
assert oneshot_output == requests[0]["output_escaped"], (
    "resident output differs from the one-shot path"
)

# One weight transfer: the load window must dominate every request window.
for index, worker_tx in enumerate(resident["resident"]["worker_tx_bytes"]):
    assert worker_tx > 0, f"worker {index} received no model bytes"
    assert worker_tx > max(req["worker_tx_bytes"][index] for req in requests), (
        f"worker {index} model load window is not distinct from request traffic"
    )

# The load window carries most of the model once; no request does.
model_bytes = resident["resident"]["model_bytes"]
assert sum(resident["resident"]["worker_tx_bytes"]) >= model_bytes // 2, (
    "load window carried less than half the model; it is not a weight transfer"
)
for request in requests:
    assert sum(request["worker_tx_bytes"]) < model_bytes, (
        "a request transferred as much as a model load; weights were not resident"
    )

for request in requests:
    assert request["prompt_tokens"] > 0
    assert request["output_tokens"] <= resident["max_tokens"]

for worker in resident["workers"]:
    assert worker["allocated_bytes"] > 0, f"{worker['endpoint']} reported no allocation"
    assert (worker["graph_compute_messages"] or 0) > 0, (
        f"{worker['endpoint']} never received GRAPH_COMPUTE"
    )

journal = sorted((evidence / "sessions").glob("*.json"))
assert journal, "no session journal record"
record = json.loads(journal[-1].read_text())
assert record["status"] == "completed", record["status"]
assert record["mode"] == "resident"
assert record["output_sha256"], "resident journal has no output hash"
print("resident session: PASS")
print(f"  protocol={resident['resident']['protocol']} load_ms={resident['resident']['model_load_ms']:.1f}")
print(f"  load bytes={resident['resident']['worker_tx_bytes']}")
print("  request bytes=" + str([r["worker_tx_bytes"] for r in requests]))
PYCHECK

echo "== resident failure paths =="
# A worker that disappears mid-session must fail the session, not report output.
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 16))" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --prompt "${PROMPT_A}" --json \
    --session-dir "${EVIDENCE}/sessions-loss" --worker-logs "${EVIDENCE}/logs-loss" \
    > /dev/null 2> "${EVIDENCE}/worker-loss.stderr" &
loss_pid=$!
worker_pid=""
for _ in $(seq 1 100); do
    worker_pid="$(pgrep -P "${loss_pid}" | head -n 1 || true)"
    if [[ -n "${worker_pid}" ]]; then
        break
    fi
    sleep 0.05
done
if [[ -z "${worker_pid}" ]]; then
    echo "could not observe a spawned worker to stop" >&2
    kill "${loss_pid}" 2> /dev/null || true
    wait "${loss_pid}" 2> /dev/null || true
    exit 1
fi
kill "${worker_pid}" 2> /dev/null || true
set +e
wait "${loss_pid}"
loss_status=$?
set -e
if [[ "${loss_status}" -eq 0 ]]; then
    echo "worker loss did not fail the session" >&2
    exit 1
fi
if ! grep -Eqi "worker|rpc|failed|error" "${EVIDENCE}/worker-loss.stderr"; then
    echo "worker loss left no diagnostic" >&2
    cat "${EVIDENCE}/worker-loss.stderr" >&2
    exit 1
fi
echo "worker-loss rejection: PASS (exit ${loss_status})"

# Reusing the same ports proves the previous session released its workers and
# executors without scanning for processes by name.
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 16))" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" --prompt "${PROMPT_A}" --json \
    --session-dir "${EVIDENCE}/sessions-reuse" --worker-logs "${EVIDENCE}/logs-reuse" \
    > "${EVIDENCE}/reuse.json"
python3 - "${EVIDENCE}" <<'PYREUSE'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
record = json.loads((evidence / "reuse.json").read_text())
assert record["requests"], "reused-port session served no request"
print("port release after worker loss: PASS")
PYREUSE

echo "resident test: PASS (3 requests, one model load, KV reset independence, one-shot parity, worker loss, cleanup)"
