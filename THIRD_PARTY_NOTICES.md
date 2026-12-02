# Third-party notices

Pocket Station's original Rust and C++ code is MIT licensed (see `LICENSE`).
Third-party components keep their own licenses and notices.

## llama.cpp and ggml (inference backend)

- Upstream: <https://github.com/ggml-org/llama.cpp>
- Pin: `6122b566b0a93aac37d1c25f107333c39dd96b8a` (release tag `b12249`)
- License: MIT
- Copyright: the llama.cpp/ggml contributors, including Georgi Gerganov.
- Boundary: built from an unmodified upstream checkout. Pocket Station adds a
  separate executor (`native/pocketstation-exec.cpp`) that links the upstream
  `llama` and `ggml-rpc` libraries. Upstream source is not committed to this
  repository; `scripts/fetch-llama.sh` fetches the exact commit.
- Included in the Android package: `share/LLAMA_CPP_LICENSE` (copied from the
  upstream checkout during packaging).

llama.cpp's RPC backend is experimental and unauthenticated. See
`docs/security.md`; do not expose it to untrusted networks.

## Synthetic test fixture

`fixtures/generate_tiny_model.py` writes a deterministic model with random
weights. It is original fixture code, MIT licensed with Pocket Station. The
generated GGUF is a test artifact, is not committed, and is not a language
model. It contains no third-party weights or tokenizer data.

## Rust dependencies

Locked in `Cargo.lock`; their licenses are available from crates.io metadata
and the respective upstream projects. No dependency is vendored into this
repository.

## Models

No model weights are distributed by this repository. Users are responsible for
the license of any GGUF model they run. The synthetic fixture exists so tests
do not need external weights.
