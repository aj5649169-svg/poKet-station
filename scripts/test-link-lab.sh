#!/usr/bin/env bash
# Link lab: RTT percentiles and bounded loopback impairment.
#
# These are host measurements. The impairment injects delay inside the
# byte-counting relay; it does not simulate a phone radio, Wi-Fi or a carrier.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${ROOT}/fixtures/generated/tiny-pocket-f32.gguf"
CTX="${CTX:-64}"
TOKENS="${TOKENS:-2}"
WORKER_PORT="${WORKER_PORT:-50120}"
BASE_PORT="${BASE_PORT:-50130}"
DELAY_MS="${DELAY_MS:-100}"
EVIDENCE="${ROOT}/target/evidence/link"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh" --precision f32
fi

worker_pid=""
cleanup() {
    if [[ -n "${worker_pid}" ]]; then
        kill "${worker_pid}" 2> /dev/null || true
        wait "${worker_pid}" 2> /dev/null || true
    fi
}
trap cleanup EXIT

echo "== start one loopback worker for probing =="
"${BIN}" worker --bind 127.0.0.1 --port "${WORKER_PORT}" --threads 1 \
    > "${EVIDENCE}/worker.log" 2>&1 &
worker_pid=$!
ready=false
for _ in $(seq 1 100); do
    if "${BIN}" status --worker "127.0.0.1:${WORKER_PORT}" > /dev/null 2>&1; then
        ready=true
        break
    fi
    sleep 0.1
done
if [[ "${ready}" != true ]]; then
    echo "worker did not become ready" >&2
    cat "${EVIDENCE}/worker.log" >&2
    exit 1
fi

echo "== RTT percentiles =="
"${BIN}" link-probe --worker "127.0.0.1:${WORKER_PORT}" --samples 15 --json \
    > "${EVIDENCE}/link.json"
python3 - "${EVIDENCE}" <<'PYLINK'
import json
import pathlib
import sys

records = json.loads((pathlib.Path(sys.argv[1]) / "link.json").read_text())
assert len(records) == 1, records
summary = records[0]["summary"]
assert summary is not None, records[0].get("error")
assert summary["samples"] == 15, summary
assert summary["min_us"] <= summary["p50_us"] <= summary["p99_us"] <= summary["max_us"], summary
assert summary["p50_us"] > 0
print("link probe: PASS")
print(
    "  p50={:.2f} ms p90={:.2f} ms p99={:.2f} ms ({} samples)".format(
        summary["p50_us"] / 1000,
        summary["p90_us"] / 1000,
        summary["p99_us"] / 1000,
        summary["samples"],
    )
)
PYLINK

echo "== impairment changes observed timing =="
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "${BASE_PORT}" --measure-network --json \
    > "${EVIDENCE}/clean.json"
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 4))" --measure-network \
    --impair-latency-ms "${DELAY_MS}" --json > "${EVIDENCE}/impaired.json"

python3 - "${EVIDENCE}" <<'PYCOMPARE'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
clean = json.loads((evidence / "clean.json").read_text())
impaired = json.loads((evidence / "impaired.json").read_text())
clean_ttft = clean["metrics"]["ttft_ms"]
impaired_ttft = impaired["metrics"]["ttft_ms"]
assert clean["verification"]["distributed_allocation_verified"]
assert impaired["verification"]["distributed_allocation_verified"]
assert impaired_ttft > clean_ttft + 20, (
    f"impairment did not show up in TTFT: clean {clean_ttft:.1f} ms, "
    f"impaired {impaired_ttft:.1f} ms"
)
print("impairment effect: PASS")
print(f"  ttft clean={clean_ttft:.2f} ms impaired={impaired_ttft:.2f} ms")
PYCOMPARE

echo "== impairment without the relay is refused =="
set +e
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 8))" --impair-latency-ms 5 \
    > "${EVIDENCE}/no-relay.stdout" 2> "${EVIDENCE}/no-relay.stderr"
status=$?
set -e
if [[ "${status}" -ne 2 ]]; then
    echo "--impair without --measure-network exited ${status}, expected 2" >&2
    cat "${EVIDENCE}/no-relay.stderr" >&2
    exit 1
fi
echo "impairment without relay: PASS (exit ${status})"

echo "link lab: PASS (percentiles, measured impairment effect, configuration guard)"
