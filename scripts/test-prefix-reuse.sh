#!/usr/bin/env bash
# Resident token-prefix reuse: planner units, request-shape correctness, the
# documented rollback fallback and a three-path benchmark.
#
# Every run here is multiprocess on one host and shares physical RAM, so the
# benchmark measures host process timings, not phone or Wi-Fi performance. The
# relay byte counts come from a separate `--measure-network` pass because the
# relay adds overhead to timings.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
MODEL="${MODEL:-${ROOT}/fixtures/generated/tiny-pocket-f32.gguf}"
CTX="${CTX:-128}"
TOKENS="${TOKENS:-8}"
TRIALS="${TRIALS:-5}"
# Below the usual Linux ephemeral range (32768-60999) so a client socket in
# TIME_WAIT cannot collide with a worker's listener, and above the range that
# scripts/test-resident.sh uses so the two gates can run back to back.
BASE_PORT="${BASE_PORT:-15120}"
EVIDENCE="${ROOT}/target/evidence/prefix-reuse"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"

P1="Once upon a time"
P2="Once upon a time there was a little robot"
P3="Once upon a time there was a little robot named Pip"
SHORTER="Once upon a"
UNRELATED="The little robot walked home"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release --locked --workspace" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh" --precision f32
fi

echo "== native prefix-plan unit tests =="
CXX="${CXX:-c++}"
"${CXX}" -std=c++17 -Wall -Wextra -Werror -I "${ROOT}/native" \
    "${ROOT}/native/tests/prefix_reuse_test.cpp" -o "${EVIDENCE}/prefix-reuse-test"
"${EVIDENCE}/prefix-reuse-test"

# The same prompt sequence is served by both resident modes. It covers a cold
# prompt, an exact repeat, two extensions, a token-level strict prefix, an
# unrelated control and a return to an earlier prompt.
SEQUENCE=("${P1}" "${P1}" "${P2}" "${P3}" "${SHORTER}" "${UNRELATED}" "${P1}")
sequence_args=()
for prompt in "${SEQUENCE[@]}"; do
    sequence_args+=(--prompt "${prompt}")
done

echo "== independent resident baseline =="
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "${BASE_PORT}" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" "${sequence_args[@]}" --json \
    --session-dir "${EVIDENCE}/sessions-independent" \
    --worker-logs "${EVIDENCE}/logs-independent" \
    > "${EVIDENCE}/independent.json"

echo "== resident with opt-in prefix reuse =="
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 10))" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" "${sequence_args[@]}" \
    --reuse-prefix --json \
    --session-dir "${EVIDENCE}/sessions-reuse" \
    --worker-logs "${EVIDENCE}/logs-reuse" \
    > "${EVIDENCE}/reuse.json"

echo "== forced rollback failure falls back to a full prefill =="
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 20))" \
    --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --prompt "${P1}" --prompt "${P2}" --prompt "${P1}" \
    --reuse-prefix --reuse-fault-rollback --json \
    --session-dir "${EVIDENCE}/sessions-fallback" \
    --worker-logs "${EVIDENCE}/logs-fallback" \
    > "${EVIDENCE}/fallback.json"

echo "== context bounds reject impossible resident requests =="
LONG_PROMPT="$(for _ in $(seq 1 40); do printf 'Once upon a time there was a little robot. '; done)"
# Case A: the prompt fits on its own but the generation budget cannot. The
# backend pads n_ctx to a multiple of 256, so the effective context here is
# 256 and a 300-token budget must be refused before any write.
set +e
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 30))" \
    --ctx 256 --max-tokens 300 --reuse-prefix --prompt "${P1}" --json \
    --session-dir "${EVIDENCE}/sessions-context-budget" \
    --worker-logs "${EVIDENCE}/logs-context-budget" \
    > "${EVIDENCE}/context-budget.json" 2> "${EVIDENCE}/context-budget.stderr"
budget_status=$?
# Case B: the prompt alone exceeds the requested context.
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 32))" \
    --ctx 16 --max-tokens "${TOKENS}" --reuse-prefix --prompt "${LONG_PROMPT}" --json \
    --session-dir "${EVIDENCE}/sessions-context-prompt" \
    --worker-logs "${EVIDENCE}/logs-context-prompt" \
    > "${EVIDENCE}/context-prompt.json" 2> "${EVIDENCE}/context-prompt.stderr"
prompt_status=$?
set -e
for pair in "budget:${budget_status}" "prompt:${prompt_status}"; do
    name="${pair%%:*}"
    status="${pair##*:}"
    if [[ "${status}" == "0" ]]; then
        echo "an impossible ${name} request was accepted" >&2
        exit 1
    fi
    if ! grep -qi "context" "${EVIDENCE}/context-${name}.stderr"; then
        echo "context ${name} rejection left no diagnostic" >&2
        cat "${EVIDENCE}/context-${name}.stderr" >&2
        exit 1
    fi
done
echo "context bounds: PASS (budget exit ${budget_status}, prompt exit ${prompt_status})"

echo "== worker loss during a reuse session =="
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 40))" \
    --ctx "${CTX}" --max-tokens 64 --reuse-prefix \
    --prompt "${P1}" --prompt "${P2}" --json \
    --session-dir "${EVIDENCE}/sessions-loss" \
    --worker-logs "${EVIDENCE}/logs-loss" \
    > "${EVIDENCE}/worker-loss.json" 2> "${EVIDENCE}/worker-loss.stderr" &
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
    echo "worker loss did not fail the reuse session" >&2
    exit 1
fi
if [[ -s "${EVIDENCE}/worker-loss.json" ]]; then
    echo "worker loss emitted a success report" >&2
    exit 1
fi
if ! grep -Eqi "worker|rpc|failed|error" "${EVIDENCE}/worker-loss.stderr"; then
    echo "worker loss left no diagnostic" >&2
    cat "${EVIDENCE}/worker-loss.stderr" >&2
    exit 1
fi
echo "worker-loss rejection: PASS (exit ${loss_status})"

echo "== correctness checks =="
python3 - "${EVIDENCE}" <<'PYCHECK'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
independent = json.loads((evidence / "independent.json").read_text())
reuse = json.loads((evidence / "reuse.json").read_text())
fallback = json.loads((evidence / "fallback.json").read_text())

# Both sessions share one executor process and report one model/context load.
for report in (independent, reuse, fallback):
    assert report["mode"] == "multiprocess_host", report["mode"]
    assert report["resident"]["protocol"] == 2
    assert report["resident"]["model_loads"] == 1
    assert report["resident"]["context_loads"] == 1
    assert report["resident"]["backend_pin"] == "03813c56e47f6cd7a9b9bc2ad8edcebed88ce342"
    assert report["verification"]["distributed_allocation_verified"]
    assert report["verification"]["distributed_compute_verified"]
    for worker in report["workers"]:
        assert worker["allocated_bytes"] > 0, worker
        assert (worker["graph_compute_messages"] or 0) > 0, worker

# Independent mode never claims reuse.
assert independent["reuse"]["requested"] is False
assert independent["reuse"]["active"] is False
for request in independent["requests"]:
    assert request["reuse_reason"] == "independent"
    assert request["matched_prefix_tokens"] == 0
    assert request["reused_prefix_tokens"] == 0
    assert request["evaluated_prompt_tokens"] == request["prompt_tokens"]

# Reuse mode negotiates the new path and keeps the token accounting exact.
assert reuse["reuse"]["requested"] is True
assert reuse["reuse"]["active"] is True
assert reuse["reuse"]["fallback_reason"] is None
requests = reuse["requests"]
assert len(requests) == 7, len(requests)
for request in requests:
    assert request["matched_prefix_tokens"] <= request["prompt_tokens"]
    assert request["reused_prefix_tokens"] <= request["matched_prefix_tokens"]
    assert (
        request["reused_prefix_tokens"] + request["evaluated_prompt_tokens"]
        == request["prompt_tokens"]
    ), request
    assert request["prefill_ms"] >= 0 and request["ttft_ms"] >= 0

# Shape by shape: cold, exact repeat, extension, extension, strict prefix,
# unrelated control, return to an earlier prompt.
assert requests[0]["reuse_reason"] == "cold_start"
assert requests[0]["reused_prefix_tokens"] == 0
assert requests[0]["evaluated_prompt_tokens"] == requests[0]["prompt_tokens"]

assert requests[1]["reuse_reason"] == "full_hit_replay"
assert requests[1]["reused_prefix_tokens"] == requests[1]["prompt_tokens"] - 1
assert requests[1]["evaluated_prompt_tokens"] == 1

assert requests[2]["reuse_reason"] == "partial_hit"
assert requests[2]["reused_prefix_tokens"] == requests[0]["prompt_tokens"]

assert requests[3]["reuse_reason"] == "partial_hit"
assert requests[3]["reused_prefix_tokens"] == requests[2]["prompt_tokens"]

assert requests[4]["reuse_reason"] == "full_hit_replay", requests[4]
assert requests[4]["evaluated_prompt_tokens"] == 1

# A text-unrelated control cannot reuse more than the evaluated history it
# was compared with. Synthetic fixtures collapse unknown bytes onto one token,
# so a byte-disjoint prompt can still share token IDs; the real-model run is
# the semantic check.
assert requests[5]["reused_prefix_tokens"] <= requests[4]["prompt_tokens"], requests[5]
assert requests[5]["reuse_reason"] in ("partial_hit", "no_prefix"), requests[5]

assert requests[6]["reuse_reason"] in ("partial_hit", "full_hit_replay")
assert requests[6]["evaluated_prompt_tokens"] > 0

# Same outputs as the independent baseline for every request, including the
# exact repeat that samples from a replayed final prompt token.
for left, right in zip(independent["requests"], requests):
    assert left["prompt_tokens"] == right["prompt_tokens"], (left, right)
    assert left["output_sha256"] == right["output_sha256"], (
        left["index"],
        left["output_escaped"],
        right["output_escaped"],
    )
    assert left["output_bytes"] > 0

assert reuse["reuse"]["prompt_tokens"] == sum(r["prompt_tokens"] for r in requests)
assert (
    reuse["reuse"]["reused_prefix_tokens"] + reuse["reuse"]["evaluated_prompt_tokens"]
    == reuse["reuse"]["prompt_tokens"]
)
assert reuse["reuse"]["reused_prefix_tokens"] > 0
# Reuse saved real prefill work: fewer prompt tokens were evaluated than sent.
assert reuse["reuse"]["evaluated_prompt_tokens"] < reuse["reuse"]["prompt_tokens"]

# Forced rollback failure: the executor clears the cache, re-evaluates the full
# prompt and still produces the independent baseline's bytes.
assert fallback["reuse"]["active"] is True
for request in fallback["requests"][1:]:
    assert request["reuse_reason"] == "rollback_failed", request
    assert request["reused_prefix_tokens"] == 0
    assert request["evaluated_prompt_tokens"] == request["prompt_tokens"]
# The fallback session served P1, P2, P1 while the baseline served seven
# prompts; compare each fallback request with the baseline request that used
# the same prompt.
baseline_by_prompt = {
    0: independent["requests"][0],
    1: independent["requests"][2],
    2: independent["requests"][6],
}
for right in fallback["requests"]:
    left = baseline_by_prompt[right["index"]]
    assert left["prompt_tokens"] == right["prompt_tokens"], right["index"]
    assert left["output_sha256"] == right["output_sha256"], right["index"]

print("prefix reuse correctness: PASS")
print(
    "  tokens: prompt={} reused={} evaluated={}".format(
        reuse["reuse"]["prompt_tokens"],
        reuse["reuse"]["reused_prefix_tokens"],
        reuse["reuse"]["evaluated_prompt_tokens"],
    )
)
for request in requests:
    print(
        "  #{index} prompt_tokens={prompt_tokens} reused={reused_prefix_tokens} "
        "evaluated={evaluated_prompt_tokens} reason={reuse_reason} "
        "prefill={prefill_ms:.2f} ms ttft={ttft_ms:.2f} ms".format(**request)
    )
PYCHECK

echo "== three-path benchmark (${TRIALS} trial(s)) =="
# The same transcript grows by one turn per request, which is the shape prefix
# reuse is for. The fourth prompt is an unrelated control.
BENCH_CTX="${BENCH_CTX:-512}"
BENCH_PREFIX="$(for _ in $(seq 1 3); do printf 'Once upon a time there was a little robot who lived in a quiet village near the hills. '; done)"
B1="${BENCH_PREFIX}The robot said"
B2="${B1} hello to the mountains."
B3="${B2} Every night he counted one more star."
CONTROL="The weather in the valley was cold and wet all week."
BENCH=("${B1}" "${B2}" "${B3}" "${CONTROL}")
bench_args=()
for prompt in "${BENCH[@]}"; do
    bench_args+=(--prompt "${prompt}")
done
for trial in $(seq 1 "${TRIALS}"); do
    port="$((BASE_PORT + 200 + trial * 20))"
    for index in 0 1 2 3; do
        "${BIN}" run --model "${MODEL}" --prompt "${BENCH[$index]}" --ctx "${BENCH_CTX}" \
            --max-tokens "${TOKENS}" --spawn-workers 2 --base-port "$((port + index))" --json \
            > "${EVIDENCE}/cold-${trial}-${index}.json"
    done
    "${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((port + 8))" \
        --ctx "${BENCH_CTX}" --max-tokens "${TOKENS}" "${bench_args[@]}" --json \
        --session-dir "${EVIDENCE}/sessions-bench-independent-${trial}" \
        --worker-logs "${EVIDENCE}/logs-bench-independent-${trial}" \
        > "${EVIDENCE}/bench-independent-${trial}.json"
    "${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((port + 12))" \
        --ctx "${BENCH_CTX}" --max-tokens "${TOKENS}" "${bench_args[@]}" \
        --reuse-prefix --json \
        --session-dir "${EVIDENCE}/sessions-bench-reuse-${trial}" \
        --worker-logs "${EVIDENCE}/logs-bench-reuse-${trial}" \
        > "${EVIDENCE}/bench-reuse-${trial}.json"
done

echo "== relay byte comparison (separate measured pass) =="
"${BIN}" run --model "${MODEL}" --prompt "${B2}" --ctx "${BENCH_CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 400))" --measure-network --json \
    > "${EVIDENCE}/measured-cold.json"
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 410))" \
    --ctx "${BENCH_CTX}" --max-tokens "${TOKENS}" "${bench_args[@]}" --measure-network --json \
    --session-dir "${EVIDENCE}/sessions-measured-independent" \
    --worker-logs "${EVIDENCE}/logs-measured-independent" \
    > "${EVIDENCE}/measured-independent.json"
"${BIN}" resident --model "${MODEL}" --spawn-workers 2 --base-port "$((BASE_PORT + 420))" \
    --ctx "${BENCH_CTX}" --max-tokens "${TOKENS}" "${bench_args[@]}" --reuse-prefix \
    --measure-network --json \
    --session-dir "${EVIDENCE}/sessions-measured-reuse" \
    --worker-logs "${EVIDENCE}/logs-measured-reuse" \
    > "${EVIDENCE}/measured-reuse.json"

python3 - "${EVIDENCE}" "${TRIALS}" <<'PYBENCH'
import json
import pathlib
import statistics
import sys

evidence = pathlib.Path(sys.argv[1])
trials = int(sys.argv[2])
GROUP = 4
# Prompt 0 is cold, 1 and 2 extend the transcript, 3 is the unrelated control.
ELIGIBLE = (1, 2)
CONTROL = 3


def median(values):
    return statistics.median(values) if values else None


def spread(values):
    return (min(values), max(values)) if values else (None, None)


cold_requests = []
independent_requests = []
reuse_requests = []
for trial in range(1, trials + 1):
    for index in range(GROUP):
        report = json.loads((evidence / f"cold-{trial}-{index}.json").read_text())
        metric = report["metrics"]
        escaped = report["output"]["escaped"]
        # The one-shot CLI appends one newline to stdout; the resident report
        # carries the model output alone.
        if escaped.endswith("\\n"):
            escaped = escaped[: -len("\\n")]
        cold_requests.append(
            {
                "prompt_tokens": metric["prompt_tokens"],
                "prefill_ms": metric["prefill_ms"],
                "ttft_ms": metric["ttft_ms"],
                "total_ms": metric["total_ms"],
                "escaped": escaped,
            }
        )
    for name, bucket in (("independent", independent_requests), ("reuse", reuse_requests)):
        report = json.loads((evidence / f"bench-{name}-{trial}.json").read_text())
        assert len(report["requests"]) == GROUP
        bucket.extend(report["requests"])

# Every path must produce the same bytes for the same prompt.
for start in range(0, len(cold_requests), GROUP):
    window = cold_requests[start : start + GROUP]
    independent_window = independent_requests[start : start + GROUP]
    reuse_window = reuse_requests[start : start + GROUP]
    for cold, resident, reused in zip(window, independent_window, reuse_window):
        assert cold["escaped"] == resident["output_escaped"], (
            cold["escaped"],
            resident["output_escaped"],
        )
        assert resident["output_sha256"] == reused["output_sha256"], (
            resident["output_escaped"],
            reused["output_escaped"],
        )
        assert resident["prompt_tokens"] == reused["prompt_tokens"]

for request in reuse_requests:
    assert (
        request["reused_prefix_tokens"] + request["evaluated_prompt_tokens"]
        == request["prompt_tokens"]
    ), request

measured_cold = json.loads((evidence / "measured-cold.json").read_text())
measured_independent = json.loads((evidence / "measured-independent.json").read_text())
measured_reuse = json.loads((evidence / "measured-reuse.json").read_text())

assert measured_cold["network_measurement"] is True
assert all(worker["network"]["tx_bytes"] > 0 for worker in measured_cold["workers"])
for report in (measured_independent, measured_reuse):
    assert report["network_measurement"] is True
    assert report["reuse"]["requested"] == (report is measured_reuse)
    for request in report["requests"]:
        assert request["worker_tx_bytes"], request["index"]
        assert all(value > 0 for value in request["worker_tx_bytes"]), request["index"]
        assert all(value > 0 for value in request["worker_rx_bytes"]), request["index"]

independent_tx = [sum(r["worker_tx_bytes"]) for r in measured_independent["requests"]]
reuse_tx = [sum(r["worker_tx_bytes"]) for r in measured_reuse["requests"]]
cold_tx = sum(worker["network"]["tx_bytes"] for worker in measured_cold["workers"])
for index in ELIGIBLE:
    assert reuse_tx[index] < independent_tx[index], (index, reuse_tx, independent_tx)
# The control legitimately shows no improvement: it may only save bytes.
assert reuse_tx[CONTROL] <= independent_tx[CONTROL], (reuse_tx, independent_tx)
assert measured_reuse["reuse"]["reused_prefix_tokens"] > 0
for index in ELIGIBLE:
    assert measured_reuse["requests"][index]["reused_prefix_tokens"] > 0
assert measured_reuse["requests"][0]["reused_prefix_tokens"] == 0


def by_index(requests, index):
    return [requests[trial * GROUP + index] for trial in range(trials)]


def path_summary(requests, reused_key):
    return {
        "requests": len(requests),
        "median_prefill_ms": median([r["prefill_ms"] for r in requests]),
        "prefill_spread_ms": spread([r["prefill_ms"] for r in requests]),
        "median_ttft_ms": median([r["ttft_ms"] for r in requests]),
        "median_total_ms": median([r["total_ms"] for r in requests]),
        "prompt_tokens": sum(r["prompt_tokens"] for r in requests),
        "reused_tokens": sum(r[reused_key] for r in requests),
        "evaluated_tokens": sum(r["evaluated_prompt_tokens"] for r in requests),
    }


def index_medians(requests):
    return {
        str(index): {
            "median_prefill_ms": median([r["prefill_ms"] for r in by_index(requests, index)]),
            "median_ttft_ms": median([r["ttft_ms"] for r in by_index(requests, index)]),
            "reused_tokens": sum(r["reused_prefix_tokens"] for r in by_index(requests, index)),
            "evaluated_tokens": sum(r["evaluated_prompt_tokens"] for r in by_index(requests, index)),
            "prompt_tokens": sum(r["prompt_tokens"] for r in by_index(requests, index)),
        }
        for index in range(GROUP)
    }


reuse_summary = path_summary(reuse_requests, "reused_prefix_tokens")
reuse_summary["eligible_median_prefill_ms"] = median(
    [r["prefill_ms"] for index in ELIGIBLE for r in by_index(reuse_requests, index)]
)
reuse_summary["control_median_prefill_ms"] = median(
    [r["prefill_ms"] for r in by_index(reuse_requests, CONTROL)]
)
reuse_summary["per_prompt"] = index_medians(reuse_requests)

reset_summary = path_summary(independent_requests, "reused_prefix_tokens")
reset_summary["eligible_median_prefill_ms"] = median(
    [r["prefill_ms"] for index in ELIGIBLE for r in by_index(independent_requests, index)]
)
reset_summary["control_median_prefill_ms"] = median(
    [r["prefill_ms"] for r in by_index(independent_requests, CONTROL)]
)
reset_summary["per_prompt"] = index_medians(independent_requests)

# The gated claim is deterministic: on requests that extend the transcript,
# reuse evaluates fewer prompt tokens than the reset baseline, and the relay
# carries fewer bytes. Prefill and TTFT improvements are measured and printed,
# not gated, because a shared CI runner can turn a real difference into noise.
assert reuse_summary["evaluated_tokens"] < reset_summary["evaluated_tokens"]

cold_summary = {
    "requests": len(cold_requests),
    "median_prefill_ms": median([r["prefill_ms"] for r in cold_requests]),
    "prefill_spread_ms": spread([r["prefill_ms"] for r in cold_requests]),
    "median_ttft_ms": median([r["ttft_ms"] for r in cold_requests]),
    "median_total_ms": median([r["total_ms"] for r in cold_requests]),
    "prompt_tokens": sum(r["prompt_tokens"] for r in cold_requests),
    "reused_tokens": 0,
    "evaluated_tokens": sum(r["prompt_tokens"] for r in cold_requests),
}

reference = json.loads((evidence / "bench-reuse-1.json").read_text())
summary = {
    "schema": 1,
    "host_mode": "multiprocess_host",
    "trials": trials,
    "model": {
        "sha256": reference["model"]["sha256"],
        "bytes": reference["model"]["bytes"],
        "architecture": reference["model"]["architecture"],
    },
    "settings": {
        "ctx": reference["ctx"],
        "threads": reference["threads"],
        "max_tokens": reference["max_tokens"],
        "tensor_split": reference["requested_tensor_split"],
        "workers": len(reference["workers"]),
        "backend": reference["resident"]["backend"],
        "backend_pin": reference["resident"]["backend_pin"],
        "resident_protocol": reference["resident"]["protocol"],
    },
    "model_loads": {
        "cold_oneshot": len(cold_requests),
        "resident_reset": trials,
        "resident_reuse": trials,
    },
    "paths": {
        "cold_oneshot": cold_summary,
        "resident_reset": reset_summary,
        "resident_reuse": reuse_summary,
    },
    "relay": {
        "note": "RPC payload bytes at the loopback relay from a separate --measure-network pass; the relay is not a link-layer measurement.",
        "cold_oneshot_worker_tx_bytes": cold_tx,
        "resident_reset_per_request_tx_bytes": independent_tx,
        "resident_reuse_per_request_tx_bytes": reuse_tx,
    },
}
(evidence / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

print(
    "model {} ({} bytes, {}) ctx={} threads={} workers={} trials={}".format(
        summary["model"]["sha256"][:16],
        summary["model"]["bytes"],
        summary["model"]["architecture"],
        summary["settings"]["ctx"],
        summary["settings"]["threads"],
        summary["settings"]["workers"],
        trials,
    )
)
header = f"{'path':22} {'req':>4} {'prefill med':>12} {'ttft med':>10} {'total med':>10} {'reused':>7} {'evaluated':>9}"
print(header)
print("-" * len(header))
for name, path in summary["paths"].items():
    print(
        f"{name:22} {path['requests']:4d} {path['median_prefill_ms']:11.2f}ms "
        f"{path['median_ttft_ms']:9.2f}ms {path['median_total_ms']:9.2f}ms "
        f"{path['reused_tokens']:7d} {path['evaluated_tokens']:9d}"
    )
print(
    "eligible prefill (prompts 1-2): reset {:.2f} ms, reuse {:.2f} ms".format(
        reset_summary["eligible_median_prefill_ms"],
        reuse_summary["eligible_median_prefill_ms"],
    )
)
print(
    "control prefill (prompt 3):     reset {:.2f} ms, reuse {:.2f} ms".format(
        reset_summary["control_median_prefill_ms"],
        reuse_summary["control_median_prefill_ms"],
    )
)
print(
    "prefill spread (min..max) reuse="
    + str(tuple(round(value, 2) for value in reuse_summary["prefill_spread_ms"]))
    + " reset="
    + str(tuple(round(value, 2) for value in reset_summary["prefill_spread_ms"]))
)
print("relay tx bytes per request: reset={} reuse={}".format(independent_tx, reuse_tx))
print("benchmark summary written to", evidence / "summary.json")
PYBENCH

trial_reuse_prefill="$(python3 - "${EVIDENCE}" <<'PYLAST'
import json
import pathlib
import sys
summary = json.loads((pathlib.Path(sys.argv[1]) / "summary.json").read_text())
print(summary["paths"]["resident_reuse"]["eligible_median_prefill_ms"])
PYLAST
)"
echo "prefix reuse test: PASS (planner units, 7 request shapes, fallback, context bounds, worker loss, ${TRIALS} trials; eligible reuse prefill median ${trial_reuse_prefill} ms)"
