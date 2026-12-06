cmake_minimum_required(VERSION 3.20)

project(pocketstation-native VERSION 0.2.0 LANGUAGES C CXX)

# Build only what Pocket Station needs from the pinned upstream tree.
set(LLAMA_BUILD_TESTS     OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_EXAMPLES  OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_SERVER    OFF CACHE BOOL "" FORCE)
set(LLAMA_BUILD_TOOLS     ON  CACHE BOOL "" FORCE) # required for ggml-rpc-server
set(LLAMA_BUILD_COMMON    ON  CACHE BOOL "" FORCE) # needed by the tools tree
set(LLAMA_BUILD_UI        OFF CACHE BOOL "" FORCE)
set(LLAMA_CURL            OFF CACHE BOOL "" FORCE)
set(LLAMA_OPENSSL         OFF CACHE BOOL "" FORCE)
set(GGML_RPC              ON  CACHE BOOL "" FORCE)
# Cross-compiles must not probe the host CPU.
if(ANDROID)
    set(GGML_NATIVE       OFF CACHE BOOL "" FORCE)
else()
    set(GGML_NATIVE       ON  CACHE BOOL "" FORCE)
endif()
# Use ggml's own CPU thread pool. This avoids host/toolchain-specific OpenMP
# runtimes and is the portable choice for Termux packaging.
set(GGML_OPENMP           OFF CACHE BOOL "" FORCE)
set(BUILD_SHARED_LIBS     OFF CACHE BOOL "" FORCE)

if(NOT DEFINED LLAMA_SOURCE_DIR)
    set(LLAMA_SOURCE_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../vendor/llama.cpp")
endif()
if(NOT EXISTS "${LLAMA_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "llama.cpp source not found at ${LLAMA_SOURCE_DIR}; run scripts/fetch-llama.sh")
endif()

add_subdirectory("${LLAMA_SOURCE_DIR}" "${CMAKE_CURRENT_BINARY_DIR}/llama.cpp" EXCLUDE_FROM_ALL)

# ---------------------------------------------------------------- engine
# One implementation of model ownership, generation, prefix reuse and
# streaming, shared by the CLI executor and the Android JNI library.
add_library(pocketstation_engine STATIC engine.cpp)
target_link_libraries(pocketstation_engine PUBLIC llama ggml ggml-rpc)
target_include_directories(pocketstation_engine PUBLIC
    "${CMAKE_CURRENT_SOURCE_DIR}"
    "${LLAMA_SOURCE_DIR}/include"
    "${LLAMA_SOURCE_DIR}/ggml/include")
target_compile_features(pocketstation_engine PUBLIC cxx_std_17)
target_compile_definitions(pocketstation_engine PUBLIC
    POCKETSTATION_VERSION="${PROJECT_VERSION}"
    POCKETSTATION_LLAMA_PIN="${POCKETSTATION_LLAMA_PIN}")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT ANDROID)
    target_link_options(pocketstation_engine PUBLIC -static-libstdc++ -static-libgcc)
endif()

# ------------------------------------------------------------------ C ABI
add_library(pocketstation_engine_abi STATIC engine_abi.cpp)
target_link_libraries(pocketstation_engine_abi PUBLIC pocketstation_engine)
set_target_properties(pocketstation_engine_abi PROPERTIES POSITION_INDEPENDENT_CODE ON)

option(POCKETSTATION_ANDROID_ONLY "Build only the Android shared library" OFF)

# ------------------------------------------------------------ CLI executor
if(NOT POCKETSTATION_ANDROID_ONLY)
    add_executable(pocketstation-exec pocketstation-exec.cpp)
    target_link_libraries(pocketstation-exec PRIVATE pocketstation_engine)

    install(TARGETS pocketstation-exec RUNTIME DESTINATION bin)

    if(ANDROID)
        set_target_properties(pocketstation-exec ggml-rpc-server PROPERTIES
            BUILD_RPATH "$ORIGIN/../lib"
            INSTALL_RPATH "$ORIGIN/../lib")
    endif()
endif()

# ------------------------------------------------ Android embeddable library
# Only the AAR build sets POCKETSTATION_ANDROID_ONLY and links the Rust
# staticlib. The Termux cross-build also uses the Android toolchain but must
# keep building the CLI, so it must not require the staticlib.
if(ANDROID AND POCKETSTATION_ANDROID_ONLY)
    if(NOT DEFINED POCKETSTATION_ANDROID_STATICLIB)
        message(FATAL_ERROR
            "POCKETSTATION_ANDROID_STATICLIB must point at libpocketstation_android.a "
            "(build it with scripts/build-android-sdk.sh)")
    endif()
    if(NOT EXISTS "${POCKETSTATION_ANDROID_STATICLIB}")
        message(FATAL_ERROR "Rust staticlib not found at ${POCKETSTATION_ANDROID_STATICLIB}")
    endif()

    add_library(pocketstation_android SHARED jni_bridge.cpp)
    # The Rust archive comes first: its objects reference the engine C ABI, and
    # a static archive only resolves symbols for objects the linker already
    # pulled in. Linking it after pocketstation_engine_abi would leave the
    # ps_engine_* references unresolved.
    target_link_libraries(pocketstation_android PRIVATE
        "${POCKETSTATION_ANDROID_STATICLIB}"
        pocketstation_engine_abi
        log dl m)
    target_compile_features(pocketstation_android PRIVATE cxx_std_17)
    set_target_properties(pocketstation_android PROPERTIES
        OUTPUT_NAME "pocketstation_android"
        # 16 KiB page-size devices (Android 15+) require every LOAD segment to
        # be 16 KiB aligned. NDK r28 defaults to this; state it explicitly so a
        # toolchain change cannot silently regress the packaging.
        LINK_FLAGS "-Wl,-z,max-page-size=16384 -Wl,-z,common-page-size=16384"
        BUILD_RPATH ""
        INSTALL_RPATH "")
endif()

# ------------------------------------------------------ host ABI regression
# Runs the same C ABI the JNI bridge calls, against a real fixture model, on a
# normal Linux host. This is not an Android runtime test.
if(NOT ANDROID)
    add_executable(pocketstation-engine-test tests/engine_abi_test.cpp)
    target_link_libraries(pocketstation-engine-test PRIVATE pocketstation_engine_abi)
    target_include_directories(pocketstation-engine-test PRIVATE "${CMAKE_CURRENT_SOURCE_DIR}")
    target_compile_features(pocketstation-engine-test PRIVATE cxx_std_17)
endif()
