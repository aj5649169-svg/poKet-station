#!/usr/bin/env bash
# Fetch the exact llama.cpp revision Pocket Station builds against.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN="6122b566b0a93aac37d1c25f107333c39dd96b8a"
TAG="b12249"
DEST="${ROOT}/vendor/llama.cpp"

if [[ -d "${DEST}/.git" ]]; then
    current="$(git -C "${DEST}" rev-parse HEAD)"
    if [[ "${current}" == "${PIN}" ]]; then
        echo "llama.cpp already at ${TAG} (${PIN})"
        exit 0
    fi
    echo "llama.cpp at ${current}, expected ${PIN}; refusing to modify a foreign checkout" >&2
    exit 1
fi

mkdir -p "${ROOT}/vendor"
git clone --filter=blob:none --no-checkout https://github.com/ggml-org/llama.cpp.git "${DEST}"
git -C "${DEST}" fetch --depth=1 origin "${PIN}"
git -C "${DEST}" checkout --detach "${PIN}"
actual="$(git -C "${DEST}" rev-parse HEAD)"
if [[ "${actual}" != "${PIN}" ]]; then
    echo "pin verification failed: ${actual} != ${PIN}" >&2
    exit 1
fi
echo "fetched llama.cpp ${TAG} (${PIN})"
