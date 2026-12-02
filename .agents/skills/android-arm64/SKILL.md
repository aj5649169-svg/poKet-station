---
name: android-arm64
description: Build and verify native Android ARM64/Termux executables.
---
# Android ARM64 / Termux
1. Verify Termux or NDK toolchain and target API, Bionic runtime, Android-compatible dependencies and actual backend build flags.
2. Pin toolchain and native backend; distinguish Linux aarch64/glibc from Android aarch64/Bionic. Do not require root or disabled OS security.
3. Inspect ELF architecture, interpreter, dynamic dependencies and packaged runtime. Provide checksums, install/build instructions, notices and executable permissions.
4. Cross-build success does not establish execution on Android. Run smoke on actual hardware/emulator if available; otherwise mark runtime tests pending.
5. Document network isolation, thermal/memory behavior, Android background limitations and clean process shutdown.
