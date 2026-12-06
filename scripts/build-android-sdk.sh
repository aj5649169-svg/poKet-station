#!/usr/bin/env bash
# Build the embeddable Android SDK AAR (arm64-v8a) and verify its native payload.
#
# Requirements (CI installs these; they are intentionally not part of the
# repository): JDK 17, Gradle 8.11+, Android SDK platform 35, NDK 28.2
# (r28c, 28.2.13676358), Rust 1.90 with the aarch64-linux-android target.
#
# This is an Android build and packaging check. It is NOT an emulator or
# physical-device runtime test.
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
NDK_VERSION="28.2.13676358"
NDK="${ANDROID_NDK:-${ANDROID_NDK_ROOT:-}}"
API="${ANDROID_API:-28}"
SDK_VERSION="${SDK_VERSION:-0.2.0}"
GRADLE="${GRADLE:-gradle}"
BUILD_DIR="${ROOT}/android"
AAR="${BUILD_DIR}/pocketstation-sdk/build/outputs/aar/pocketstation-sdk-release.aar"
STATICLIB="${ROOT}/target/aarch64-linux-android/release/libpocketstation_android.a"
DIST="${ROOT}/dist/android-sdk"
NAME="pocketstation-sdk-${SDK_VERSION}"

fail() {
    echo "error: $*" >&2
    exit 1
}

[[ -n "${NDK}" ]] || fail "set ANDROID_NDK to the NDK ${NDK_VERSION} (r28.2) root"
[[ -f "${NDK}/source.properties" ]] || fail "NDK metadata missing at ${NDK}/source.properties"
if ! grep -q "Pkg.Revision = ${NDK_VERSION}" "${NDK}/source.properties"; then
    fail "NDK ${NDK_VERSION} (r28.2) is required; found: $(grep 'Pkg.Revision' "${NDK}/source.properties" || true)"
fi
command -v "${GRADLE}" >/dev/null 2>&1 || fail "gradle is not on PATH"
command -v cargo >/dev/null 2>&1 || fail "cargo is not on PATH"
command -v readelf >/dev/null 2>&1 || fail "readelf is required for ELF verification"

"${ROOT}/scripts/fetch-llama.sh"

echo "building the Rust staticlib for arm64-v8a"
if ! rustup target list --installed | grep -qx aarch64-linux-android; then
    rustup target add aarch64-linux-android
fi
cargo build --release --locked --target aarch64-linux-android -p pocketstation-android
[[ -f "${STATICLIB}" ]] || fail "Rust staticlib not found at ${STATICLIB}"

echo "building the AAR and running JVM unit tests"
"${GRADLE}" -p "${BUILD_DIR}" --no-daemon --stacktrace \
    "-PpocketstationStaticLib=${STATICLIB}" \
    :pocketstation-sdk:testDebugUnitTest \
    :pocketstation-sdk:assembleRelease

[[ -f "${AAR}" ]] || fail "AAR not found at ${AAR}"

WORK="$(mktemp -d)"
trap 'rm -rf "${WORK}"' EXIT
unzip -q "${AAR}" -d "${WORK}"

JNI_DIR="${WORK}/jni/arm64-v8a"
[[ -d "${JNI_DIR}" ]] || fail "AAR has no jni/arm64-v8a directory"
[[ -f "${JNI_DIR}/libpocketstation_android.so" ]] ||
    fail "AAR is missing libpocketstation_android.so"
[[ -f "${WORK}/classes.jar" ]] || fail "AAR is missing classes.jar"

for library in "${JNI_DIR}"/*.so; do
    name="$(basename "${library}")"
    # Android 15+ 16 KiB page devices require every LOAD segment aligned to
    # 0x4000. A 4 KiB-aligned library loads on older devices but fails to map
    # on 16 KiB kernels.
    while read -r alignment; do
        [[ "${alignment}" == "0x4000" ]] ||
            fail "${name}: LOAD segment alignment ${alignment} is not 0x4000 (16 KiB)"
    done < <(readelf -lW "${library}" | awk '$1 == "LOAD" { print $NF }')

    if readelf -dW "${library}" | grep -E "NEEDED.*(libllama|libggml)" >/dev/null; then
        fail "${name}: llama.cpp must be linked statically, not as a shared dependency"
    fi

    # Reject absolute or traversal paths in DT_NEEDED entries.
    while read -r needed; do
        case "${needed}" in
            /*|*..*) fail "${name}: unsafe DT_NEEDED entry ${needed}" ;;
        esac
    done < <(readelf -dW "${library}" | sed -n 's/.*NEEDED.*\[\(.*\)\]/\1/p')

    echo "${name} LOAD alignment: 16 KiB"
    readelf -dW "${library}" | sed -n 's/.*NEEDED.*\[\(.*\)\]/  needs \1/p'
done

# The NDK may link the C++ runtime statically or share it. If any packaged
# library was linked against the shared runtime, the AAR must carry it too.
if readelf -dW "${JNI_DIR}"/*.so | grep -q "NEEDED.*libc++_shared.so"; then
    [[ -f "${JNI_DIR}/libc++_shared.so" ]] ||
        fail "the JNI library links libc++_shared.so but the AAR does not package it"
fi

# The JNI symbols must exist in the packaged library; a silent rename breaks
# every call at runtime while still producing a valid AAR.
if ! nm -D --defined-only "${JNI_DIR}/libpocketstation_android.so" |
    grep -q "Java_org_pocketstation_sdk_NativeBridge_nativeSessionCreate"; then
    fail "the JNI symbol Java_org_pocketstation_sdk_NativeBridge_nativeSessionCreate is missing"
fi

mkdir -p "${DIST}"
cp "${AAR}" "${DIST}/${NAME}.aar"
(
    cd "${DIST}"
    sha256sum "${NAME}.aar" >"${NAME}.aar.sha256"
)

echo
echo "AAR:    ${DIST}/${NAME}.aar ($(stat -c '%s' "${DIST}/${NAME}.aar") bytes)"
echo "SHA256: $(cut -d' ' -f1 "${DIST}/${NAME}.aar.sha256")"
