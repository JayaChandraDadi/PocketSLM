cmake_minimum_required(VERSION 3.20)
project(pocketslm LANGUAGES C CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
if (NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE RelWithDebInfo)  # keep symbols for perf
endif()

option(POCKET_WITH_LLAMA "Build pocket-server against llama.cpp" OFF)
option(POCKET_CUDA "Build llama.cpp with CUDA (needs POCKET_WITH_LLAMA)" OFF)
set(POCKET_LLAMA_TAG "v1.1.1" CACHE STRING "llama.cpp git tag to build against")

# ------------------------------------------------------------------ core library
add_library(pocketslm STATIC src/sampler.cpp src/prefix_cache.cpp)
target_include_directories(pocketslm PUBLIC include)
if (CMAKE_CXX_COMPILER_ID MATCHES "GNU|Clang")
  target_compile_options(pocketslm PRIVATE -Wall -Wextra -Wpedantic -fno-omit-frame-pointer)
endif()

add_executable(pocketslm-tests tests/test_main.cpp)
target_link_libraries(pocketslm-tests PRIVATE pocketslm)

add_executable(bench-sampler tools/bench_sampler.cpp)
target_link_libraries(bench-sampler PRIVATE pocketslm)

enable_testing()
add_test(NAME pocketslm-tests COMMAND pocketslm-tests)

# ------------------------------------------------------------------ llama.cpp integration
if (POCKET_WITH_LLAMA)
  include(FetchContent)
  set(LLAMA_BUILD_TESTS    OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_TOOLS    OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_EXAMPLES OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_SERVER   OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_APP      OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_COMMON   OFF CACHE BOOL "" FORCE)
  set(LLAMA_BUILD_HTML     OFF CACHE BOOL "" FORCE)
  set(GGML_CUDA ${POCKET_CUDA} CACHE BOOL "" FORCE)
  # Point at an existing checkout with -DFETCHCONTENT_SOURCE_DIR_LLAMA_CPP=/path/to/llama.cpp
  FetchContent_Declare(llama_cpp
    GIT_REPOSITORY https://github.com/ggml-org/llama.cpp.git
    GIT_TAG        ${POCKET_LLAMA_TAG}
    GIT_SHALLOW    TRUE)
  FetchContent_MakeAvailable(llama_cpp)

  # cpp-httplib and nlohmann/json are vendored inside llama.cpp; reuse them.
  add_library(pocket-httplib STATIC ${llama_cpp_SOURCE_DIR}/vendor/cpp-httplib/httplib.cpp)
  target_include_directories(pocket-httplib PUBLIC ${llama_cpp_SOURCE_DIR}/vendor/cpp-httplib)
  target_compile_options(pocket-httplib PRIVATE -w)
  find_package(Threads REQUIRED)
  target_link_libraries(pocket-httplib PUBLIC Threads::Threads)

  add_executable(pocket-server tools/pocket_server.cpp)
  target_include_directories(pocket-server PRIVATE ${llama_cpp_SOURCE_DIR}/vendor)
  target_link_libraries(pocket-server PRIVATE pocketslm llama pocket-httplib)
  target_compile_options(pocket-server PRIVATE -fno-omit-frame-pointer)
endif()
