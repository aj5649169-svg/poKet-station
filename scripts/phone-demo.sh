#!/usr/bin/env bash
# Controller-side helper for a manual two- or three-phone demo.
#
# Run this on the controller phone, after the workers are listening on the
# trusted LAN. It intentionally uses the manual-worker path: the controller
# cannot read remote worker logs, so compute participation remains unverified
# unless you collect each worker's GRAPH_COMPUTE output separately.
#
# Example:
#   export MODEL="$HOME/models/model.gguf"
#   export WORKERS="192.168.43.21:50052,192.168.43.22:50052"
#   export MEMORY=2GiB CTX=512 TOKENS=32 PROMPT="Explain photosynthesis"
#   ./scripts/phone-demo.sh status
#   ./scripts/phone-demo.sh plan
#   ./scripts/phone-demo.sh run
set -euo pipefail

MODE="${1:-}"
WORKERS="${WORKERS:-}"
MODEL="${MODEL:-}"
MEMORY="${MEMORY:-2GiB}"
CTX="${CTX:-512}"
TOKENS="${TOKENS:-32}"
PROMPT="${PROMPT:-Explain photosynthesis}"
TIMEOUT="${TIMEOUT:-600}"

case "${MODE}" in
    status|plan|run) ;;
    *)
        echo "usage: WORKERS=HOST:PORT[,HOST:PORT...] MODEL=/path/model.gguf $0 {status|plan|run}" >&2
        exit 2
        ;;
esac

if [[ -z "${WORKERS}" ]]; then
    echo "WORKERS is required, e.g. 192.168.43.21:50052,192.168.43.22:50052" >&2
    exit 2
fi
if [[ "${MODE}" != "status" && -z "${MODEL}" ]]; then
    echo "MODEL is required for ${MODE}" >&2
    exit 2
fi

IFS=',' read -r -a endpoints <<< "${WORKERS}"
if (( ${#endpoints[@]} < 2 )); then
    echo "at least two worker endpoints are required" >&2
    exit 2
fi

worker_args=()
plan_args=()
for endpoint in "${endpoints[@]}"; do
    worker_args+=(--worker "${endpoint}")
    plan_args+=(--worker "${endpoint}=${MEMORY}")
done

case "${MODE}" in
    status)
        pocketstation status "${worker_args[@]}"
        ;;
    plan)
        pocketstation plan --model "${MODEL}" --ctx "${CTX}" "${plan_args[@]}"
        ;;
    run)
        # Non-loopback raw RPC is unauthenticated; this flag is an explicit
        # acknowledgement, not transport security. Prefer the SSH tunnel path
        # in docs/security.md when the LAN is not fully trusted.
        pocketstation run --model "${MODEL}" --ctx "${CTX}" --max-tokens "${TOKENS}" \
            --prompt "${PROMPT}" "${worker_args[@]}" \
            --timeout "${TIMEOUT}" --allow-trusted-lan --allow-unverified-compute
        ;;
esac
