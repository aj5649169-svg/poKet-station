plugins {
    id("com.android.library")
    id("org.jetbrains.kotlin.android")
}

// The Rust staticlib is produced by scripts/build-android-sdk.sh before Gradle
// runs. The default matches `cargo build --release --target
// aarch64-linux-android -p pocketstation-android`.
val repoRoot: File = rootDir.parentFile
val staticLib: String =
    providers.gradleProperty("pocketstationStaticLib").orNull
        ?: File(repoRoot, "target/aarch64-linux-android/release/libpocketstation_android.a").absolutePath

android {
    namespace = "org.pocketstation.sdk"
    compileSdk = 35
    ndkVersion = "28.2.13676358"

    defaultConfig {
        minSdk = 28
        consumerProguardFiles("consumer-rules.pro")
        ndk {
            // arm64-v8a only: llama.cpp is not built for 32-bit or x86 ABIs.
            abiFilters += listOf("arm64-v8a")
        }
    }

    buildTypes {
        release {
            isMinifyEnabled = false
        }
    }

    compileOptions {
        sourceCompatibility = JavaVersion.VERSION_17
        targetCompatibility = JavaVersion.VERSION_17
    }

    kotlinOptions {
        jvmTarget = "17"
    }

    externalNativeBuild {
        cmake {
            path = file("src/main/cpp/CMakeLists.txt")
            version = "3.22.1"
        }
    }

    defaultConfig {
        externalNativeBuild {
            cmake {
                arguments += listOf(
                    "-DPOCKETSTATION_ANDROID_STATICLIB=$staticLib",
                    "-DLLAMA_SOURCE_DIR=${File(repoRoot, "vendor/llama.cpp").absolutePath}",
                )
                // 16 KiB page alignment is set on the target in native/CMakeLists.txt.
            }
        }
    }

    packaging {
        jniLibs {
            useLegacyPackaging = false
        }
    }

    buildFeatures {
        buildConfig = false
    }

    testOptions {
        unitTests.isReturnDefaultValues = true
    }

    lint {
        abortOnError = true
        // The AAR itself has no activities to check.
        checkReleaseBuilds = false
    }
}

dependencies {
    implementation("androidx.core:core-ktx:1.13.1")
    implementation("org.jetbrains.kotlinx:kotlinx-coroutines-android:1.8.1")

    testImplementation("junit:junit:4.13.2")
    testImplementation("org.jetbrains.kotlinx:kotlinx-coroutines-test:1.8.1")
}
