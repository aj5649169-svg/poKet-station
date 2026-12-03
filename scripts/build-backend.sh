#!/usr/bin/env bash
# Build the pinned native backend and write backend-manifest.json.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN="03813c56e47f6cd7a9b9bc2ad8edcebed88ce342"
TAG="b12658"
BUILD_DIR="${ROOT}/native/build"
CMAKE="${CMAKE:-cmake}"

"${ROOT}/scripts/fetch-llama.sh"

"${CMAKE}" -S "${ROOT}/native" -B "${BUILD_DIR}" \
    -G "${CMAKE_GENERATOR:-Ninja}" \
    -DCMAKE_BUILD_TYPE="${CMAKE_BUILD_TYPE:-Release}" \
    -DPOCKETSTATION_LLAMA_PIN="${PIN}"
"${CMAKE}" --build "${BUILD_DIR}" --target pocketstation-exec ggml-rpc-server \
    -j "${BUILD_JOBS:-$(nproc)}"

EXECUTOR="${BUILD_DIR}/pocketstation-exec"
RPC_SERVER="${BUILD_DIR}/bin/ggml-rpc-server"
if [[ ! -x "${EXECUTOR}" || ! -x "${RPC_SERVER}" ]]; then
    echo "backend binaries were not produced" >&2
    exit 1
fi

executor_sha="$(sha256sum "${EXECUTOR}" | cut -d' ' -f1)"
rpc_sha="$(sha256sum "${RPC_SERVER}" | cut -d' ' -f1)"
cat > "${BUILD_DIR}/backend-manifest.json" <<EOF
{
  "schema": 1,
  "llama_pin": "${PIN}",
  "llama_tag": "${TAG}",
  "executor_sha256": "${executor_sha}",
  "rpc_server_sha256": "${rpc_sha}"
}
EOF
echo "wrote ${BUILD_DIR}/backend-manifest.json"
