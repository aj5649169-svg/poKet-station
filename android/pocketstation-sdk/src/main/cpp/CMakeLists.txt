cmake_minimum_required(VERSION 3.22)

# The AAR build reuses the repository's native project so the engine, the C ABI
# and the 16 KiB page flags have exactly one definition. The CLI that the
# Termux package needs is skipped.
project(pocketstation-android-sdk LANGUAGES C CXX)

set(POCKETSTATION_ANDROID_ONLY ON CACHE BOOL "" FORCE)
set(LLAMA_SOURCE_DIR "${CMAKE_CURRENT_LIST_DIR}/../../../../../vendor/llama.cpp" CACHE PATH "")

add_subdirectory("${CMAKE_CURRENT_LIST_DIR}/../../../../../native" native)
