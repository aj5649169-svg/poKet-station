// Versions are pinned so the AAR is reproducible in CI. AGP 8.7.3 supports
// compileSdk 35; the NDK is the r28c build of NDK r28.2.
plugins {
    id("com.android.library") version "8.7.3" apply false
    id("org.jetbrains.kotlin.android") version "2.0.21" apply false
}
