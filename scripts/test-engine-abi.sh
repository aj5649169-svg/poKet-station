#!/usr/bin/env bash
# Host regression for the C ABI the JNI bridge calls. It uses the same engine
# and worker code as the Android library, against the deterministic fixture.
#
# This is a Linux host test, not an Android runtime test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
BUILD_DIR="${BUILD_DIR:-${ROOT}/native/build}"
MODEL="${MODEL:-${ROOT}/fixtures/generated/tiny-pocket-f16.gguf}"
CTX="${CTX:-64}"
CMAKE="${CMAKE:-cmake}"

if [[ ! -f "${MODEL}" ]]; then
    echo "fixture not found at ${MODEL}; run ./scripts/gen-fixture.sh --precision f16" >&2
    exit 1
fi

if [[ ! -f "${BUILD_DIR}/CMakeCache.txt" ]]; then
    "${ROOT}/scripts/build-backend.sh"
fi

"${CMAKE}" --build "${BUILD_DIR}" --target pocketstation-engine-test \
    -j "${BUILD_JOBS:-$(nproc)}"

"${BUILD_DIR}/pocketstation-engine-test" --model "${MODEL}" --ctx "${CTX}"
