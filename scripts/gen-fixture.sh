#!/usr/bin/env bash
# Generate the deterministic synthetic GGUF fixture.
#
# Requires NumPy and PyYAML on PYTHONPATH. CI installs them into .tools/pylibs;
# locally you can do the same:
#   python3 -m pip install --target .tools/pylibs numpy pyyaml
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
if [[ ! -d "${ROOT}/vendor/llama.cpp/gguf-py" ]]; then
    "${ROOT}/scripts/fetch-llama.sh"
fi
export PYTHONPATH="${ROOT}/.tools/pylibs${PYTHONPATH:+:${PYTHONPATH}}"
python3 "${ROOT}/fixtures/generate_tiny_model.py" "$@"
