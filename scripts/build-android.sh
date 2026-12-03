#!/usr/bin/env bash
# Cross-build Pocket Station for Android arm64-v8a / Termux and inspect the ELF.
#
# Requirements:
#   ANDROID_NDK (or ANDROID_NDK_ROOT) pointing at an NDK, e.g. r27c
#   rustup target add aarch64-linux-android
#   cmake, ninja, readelf
#
# Cross-compilation and ELF inspection are NOT a Termux runtime test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PIN="03813c56e47f6cd7a9b9bc2ad8edcebed88ce342"
TAG="b12658"
API="${ANDROID_API:-28}"
NDK="${ANDROID_NDK:-${ANDROID_NDK_ROOT:-}}"
BUILD_DIR="${ROOT}/native/build-android"
DIST_ROOT="${ROOT}/dist"
PACKAGE="${DIST_ROOT}/pocketstation-android-arm64"
CMAKE="${CMAKE:-cmake}"

if [[ -z "${NDK}" || ! -f "${NDK}/build/cmake/android.toolchain.cmake" ]]; then
    echo "set ANDROID_NDK to an Android NDK root (toolchain file not found)" >&2
    exit 1
fi

HOST_TAG="linux-x86_64"
case "$(uname -s)" in
    Darwin) HOST_TAG="darwin-x86_64" ;;
esac
CLANG="${NDK}/toolchains/llvm/prebuilt/${HOST_TAG}/bin/aarch64-linux-android${API}-clang"
if [[ ! -x "${CLANG}" ]]; then
    echo "NDK clang not found at ${CLANG}" >&2
    exit 1
fi

"${ROOT}/scripts/fetch-llama.sh"

"${CMAKE}" -S "${ROOT}/native" -B "${BUILD_DIR}" \
    -G "${CMAKE_GENERATOR:-Ninja}" \
    -DCMAKE_BUILD_TYPE=Release \
    -DCMAKE_TOOLCHAIN_FILE="${NDK}/build/cmake/android.toolchain.cmake" \
    -DANDROID_ABI=arm64-v8a \
    -DANDROID_PLATFORM="android-${API}" \
    -DPOCKETSTATION_LLAMA_PIN="${PIN}"
"${CMAKE}" --build "${BUILD_DIR}" --target pocketstation-exec ggml-rpc-server \
    -j "${BUILD_JOBS:-$(nproc)}"

if ! rustup target list --installed | grep -qx aarch64-linux-android; then
    rustup target add aarch64-linux-android
fi
RUSTFLAGS='-C link-arg=-Wl,-rpath,$ORIGIN/../lib' \
CARGO_TARGET_AARCH64_LINUX_ANDROID_LINKER="${CLANG}" \
    cargo build --release --locked --target aarch64-linux-android -p pocketstation-cli

rm -rf "${PACKAGE}"
mkdir -p "${PACKAGE}/bin" "${PACKAGE}/share"
cp "${ROOT}/target/aarch64-linux-android/release/pocketstation" "${PACKAGE}/bin/"
cp "${BUILD_DIR}/pocketstation-exec" "${PACKAGE}/bin/"
cp "${BUILD_DIR}/bin/ggml-rpc-server" "${PACKAGE}/bin/"
cp "${ROOT}/THIRD_PARTY_NOTICES.md" "${PACKAGE}/share/"
cp "${ROOT}/LICENSE" "${PACKAGE}/share/"
cp "${ROOT}/docs/termux.md" "${PACKAGE}/share/"
cp "${ROOT}/scripts/phone-demo.sh" "${PACKAGE}/share/"
cp "${ROOT}/vendor/llama.cpp/LICENSE" "${PACKAGE}/share/LLAMA_CPP_LICENSE"
chmod 755 "${PACKAGE}/bin/"* "${PACKAGE}/share/phone-demo.sh"
executor_sha="$(sha256sum "${PACKAGE}/bin/pocketstation-exec" | cut -d' ' -f1)"
rpc_sha="$(sha256sum "${PACKAGE}/bin/ggml-rpc-server" | cut -d' ' -f1)"
cat > "${PACKAGE}/backend-manifest.json" <<EOF
{
  "schema": 1,
  "llama_pin": "${PIN}",
  "llama_tag": "${TAG}",
  "executor_sha256": "${executor_sha}",
  "rpc_server_sha256": "${rpc_sha}"
}
EOF

inspect() {
    local binary="$1"
    local require_interpreter="$2"
    echo "== ${binary}"
    readelf -h "${binary}" | grep -E "Class:|Machine:|Type:"
    if ! readelf -h "${binary}" | grep -q "AArch64"; then
        echo "ERROR: ${binary} is not AArch64" >&2
        exit 1
    fi
    if [[ "${require_interpreter}" == "yes" ]] &&
       ! readelf -l "${binary}" | grep -q "/system/bin/linker64"; then
        echo "ERROR: ${binary} does not use the Android linker" >&2
        exit 1
    fi
    if readelf -d "${binary}" | grep -Eq "libc\\.so\\.6|libpthread\\.so\\.0|libgcc_s"; then
        echo "ERROR: ${binary} depends on a glibc-era host library" >&2
        exit 1
    fi
    readelf -d "${binary}" | grep NEEDED || true
}

for binary in "${PACKAGE}/bin/pocketstation" "${PACKAGE}/bin/pocketstation-exec" \
              "${PACKAGE}/bin/ggml-rpc-server"; do
    inspect "${binary}" yes
done


tar -czf "${DIST_ROOT}/pocketstation-android-arm64.tar.gz" -C "${DIST_ROOT}" pocketstation-android-arm64
(cd "${DIST_ROOT}" && sha256sum pocketstation-android-arm64.tar.gz \
    > pocketstation-android-arm64.tar.gz.sha256)
echo "packaged ${DIST_ROOT}/pocketstation-android-arm64.tar.gz"
echo "llama.cpp ${TAG} (${PIN}); Android API ${API}; ABI arm64-v8a"
