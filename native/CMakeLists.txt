cmake_minimum_required(VERSION 3.20)

project(pocketstation-native VERSION 0.1.0 LANGUAGES C CXX)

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

add_executable(pocketstation-exec pocketstation-exec.cpp)
target_link_libraries(pocketstation-exec PRIVATE llama ggml ggml-rpc)
target_include_directories(pocketstation-exec PRIVATE
    "${LLAMA_SOURCE_DIR}/include"
    "${LLAMA_SOURCE_DIR}/ggml/include")
target_compile_features(pocketstation-exec PRIVATE cxx_std_17)
target_compile_definitions(pocketstation-exec PRIVATE
    POCKETSTATION_VERSION="${PROJECT_VERSION}"
    POCKETSTATION_LLAMA_PIN="${POCKETSTATION_LLAMA_PIN}")
if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU" AND NOT ANDROID)
    target_link_options(pocketstation-exec PRIVATE -static-libstdc++ -static-libgcc)
endif()

install(TARGETS pocketstation-exec RUNTIME DESTINATION bin)

if(ANDROID)
    set_target_properties(pocketstation-exec ggml-rpc-server PROPERTIES
        BUILD_RPATH "$ORIGIN/../lib"
        INSTALL_RPATH "$ORIGIN/../lib")
endif()
