#!/usr/bin/env bash
# Live cache quota: prune worker caches while inference is running and report
# what was removed. The lock that makes concurrent cleanup safe is covered by
# unit tests; this script proves the live path end to end on a host.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BIN="${ROOT}/target/release/pocketstation"
# The upstream tensor cache only stores tensors above its own size threshold;
# the synthetic fixture is below it, so prefer the real 15M model when present.
if [[ -f "${ROOT}/.tools/models/stories15M.gguf" ]]; then
    MODEL="${MODEL:-${ROOT}/.tools/models/stories15M.gguf}"
else
    MODEL="${MODEL:-${ROOT}/fixtures/generated/tiny-pocket-f32.gguf}"
fi
CTX="${CTX:-64}"
TOKENS="${TOKENS:-4}"
BASE_PORT="${BASE_PORT:-50150}"
QUOTA="${QUOTA:-64K}"
EVIDENCE="${ROOT}/target/evidence/quota"
rm -rf "${EVIDENCE}"
mkdir -p "${EVIDENCE}"

if [[ ! -x "${BIN}" ]]; then
    echo "missing ${BIN}; run: cargo build --release" >&2
    exit 1
fi
if [[ ! -f "${MODEL}" ]]; then
    "${ROOT}/scripts/gen-fixture.sh" --precision f32
fi

echo "== live quota during a distributed run =="
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "${BASE_PORT}" \
    --cache-dir "${EVIDENCE}/cache" --cache-max-bytes "${QUOTA}" --cache-live-quota --json \
    > "${EVIDENCE}/run.json"

python3 - "${EVIDENCE}" <<'PYQUOTA'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
report = json.loads((evidence / "run.json").read_text())
assert report["verification"]["distributed_allocation_verified"], "run was not verified"
notes = report["verification"]["notes"]
live = [note for note in notes if "live cache quota" in note]
assert live, notes
assert "removed 0 file(s)" not in live[0], live[0]
print("live quota note:", live[0])
PYQUOTA

"${BIN}" cache status --dir "${EVIDENCE}/cache" --json > "${EVIDENCE}/status.json"
python3 - "${EVIDENCE}" <<'PYSTAT'
import json
import pathlib
import sys

evidence = pathlib.Path(sys.argv[1])
status = json.loads((evidence / "status.json").read_text())
quota = 64 * 1024
assert status["bytes"] <= quota, f"cache holds {status['bytes']} B over the {quota} B quota"
print(f"cache after run: PASS ({status['files']} file(s), {status['bytes']} B)")
PYSTAT

echo "== the flag requires a cache root and a bound =="
set +e
"${BIN}" run --model "${MODEL}" --prompt "hello" --ctx "${CTX}" --max-tokens "${TOKENS}" \
    --spawn-workers 2 --base-port "$((BASE_PORT + 4))" --cache-live-quota \
    > "${EVIDENCE}/missing.stdout" 2> "${EVIDENCE}/missing.stderr"
status=$?
set -e
if [[ "${status}" -ne 2 ]]; then
    echo "--cache-live-quota without a cache exited ${status}, expected 2" >&2
    cat "${EVIDENCE}/missing.stderr" >&2
    exit 1
fi
echo "live quota without cache: PASS (exit ${status})"

echo "quota test: PASS (live pruning bound held, configuration required)"
