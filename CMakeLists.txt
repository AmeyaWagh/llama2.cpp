cmake_minimum_required (VERSION 3.16.3)
# NOTE: deliberately not named BUILD_TESTS. CMake option()/cache variables are
# process-wide, so reusing the submodule's BUILD_TESTS name here would also
# flip on third_party/transformers-lite-cpp's own tests subdirectory, which
# defines its own test_tensor/test_memory targets and collides with the
# targets defined below.
option(LLAMA2CPP_BUILD_TESTS "Build unit tests" ON)
project(llama2cpp
        VERSION 0.1.0
        LANGUAGES CXX 
        DESCRIPTION "llama2 inference in C++"
        )

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON CACHE INTERNAL "")

option(BUILD_EXAMPLES "Build examples" OFF)

# Apple Clang has no OpenMP of its own: use Homebrew's libomp (`brew install libomp`).
if(APPLE AND CMAKE_CXX_COMPILER_ID STREQUAL "AppleClang" AND NOT OpenMP_CXX_FLAGS)
    find_program(BREW_EXECUTABLE brew)
    if(BREW_EXECUTABLE)
        execute_process(COMMAND ${BREW_EXECUTABLE} --prefix libomp
                        OUTPUT_VARIABLE LIBOMP_PREFIX
                        OUTPUT_STRIP_TRAILING_WHITESPACE ERROR_QUIET)
    endif()
    if(LIBOMP_PREFIX AND EXISTS "${LIBOMP_PREFIX}/lib/libomp.dylib")
        set(OpenMP_CXX_FLAGS "-Xpreprocessor -fopenmp -I${LIBOMP_PREFIX}/include")
        set(OpenMP_CXX_LIB_NAMES "omp")
        set(OpenMP_omp_LIBRARY "${LIBOMP_PREFIX}/lib/libomp.dylib")
    else()
        message(WARNING "OpenMP not found; the kernels will run on one thread. Install it with `brew install libomp`.")
    endif()
endif()
find_package(OpenMP)

set(CMAKE_CXX_FLAGS_DEBUG "-g")
set(CMAKE_CXX_FLAGS_RELEASE "-O3")

include_directories(include)

# Keep the submodule's own tests off even if an old cache still has BUILD_TESTS=ON
# (see the note on LLAMA2CPP_BUILD_TESTS above). A normal variable overrides its option().
set(BUILD_TESTS OFF)
add_subdirectory(third_party/transformers-lite-cpp)

add_library(llama2cpp_core SHARED)
target_sources(llama2cpp_core
        PUBLIC
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/llama2.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/sampler.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/tokenizer.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/utils.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/hf_loader.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/json_lite.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/llama3_tokenizer.hpp
        ${PROJECT_SOURCE_DIR}/include/${PROJECT_NAME}/unicode_tables.hpp
)

target_include_directories(llama2cpp_core PUBLIC
  $<BUILD_INTERFACE:${CMAKE_CURRENT_SOURCE_DIR}/include/llama2cpp>
  $<INSTALL_INTERFACE:include/llama2cpp_core>
)
set_target_properties(llama2cpp_core PROPERTIES LINKER_LANGUAGE CXX)
target_link_libraries(llama2cpp_core transformers_lite)
if(OpenMP_CXX_FOUND)
    target_link_libraries(llama2cpp_core OpenMP::OpenMP_CXX)
endif()

add_executable(
    run_llama src/main.cpp
)
target_link_libraries(run_llama PRIVATE llama2cpp_core)
# AddressSanitizer keeps the compiler from vectorizing the kernels, so only use it in Debug builds.
target_compile_options(run_llama PRIVATE $<$<CONFIG:Debug>:-fsanitize=address>)
target_link_options(run_llama PRIVATE $<$<CONFIG:Debug>:-fsanitize=address>)
if(ENABLE_AVX512 AND CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    # GCC with ASan and AVX-512 crashes on misaligned 64-byte struct copies. The
    # submodule works around it for its own targets only; do the same here.
    include(CheckCXXCompilerFlag)
    check_cxx_compiler_flag("-mmove-max=256 -mstore-max=256" HAS_MOVE_MAX)
    if(HAS_MOVE_MAX)
        target_compile_options(run_llama PRIVATE $<$<CONFIG:Debug>:-mmove-max=256> $<$<CONFIG:Debug>:-mstore-max=256>)
    endif()
endif()

if(LLAMA2CPP_BUILD_TESTS)
    enable_testing()

    include(FetchContent)
    FetchContent_Declare(
        googletest
        GIT_REPOSITORY https://github.com/google/googletest.git
        GIT_TAG v1.14.0
    )
    FetchContent_MakeAvailable(googletest)

    add_executable(test_tokenizer tests/test_tokenizer.cpp)
    target_compile_definitions(test_tokenizer PRIVATE
        LLAMA2CPP_TOKENIZER_BIN="${PROJECT_SOURCE_DIR}/tokenizer.bin")
    target_link_libraries(test_tokenizer PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_tokenizer COMMAND test_tokenizer)

    add_executable(test_tensor tests/test_tensor.cpp)
    target_link_libraries(test_tensor PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_tensor COMMAND test_tensor)

    add_executable(test_hf_loader tests/test_hf_loader.cpp)
    target_link_libraries(test_hf_loader PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_hf_loader COMMAND test_hf_loader)

    add_executable(test_sampler tests/test_sampler.cpp)
    target_link_libraries(test_sampler PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_sampler COMMAND test_sampler)

    add_executable(test_llama3 tests/test_llama3.cpp)
    target_link_libraries(test_llama3 PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_llama3 COMMAND test_llama3)

    add_executable(test_llama2 tests/test_llama2.cpp)
    target_compile_definitions(test_llama2 PRIVATE
        LLAMA2CPP_TOKENIZER_BIN="${PROJECT_SOURCE_DIR}/tokenizer.bin")
    target_link_libraries(test_llama2 PRIVATE llama2cpp_core GTest::gtest_main)
    add_test(NAME test_llama2 COMMAND test_llama2)
    # The test model is tiny, so many threads only slow it down.
    set_tests_properties(test_llama2 PROPERTIES ENVIRONMENT "OMP_NUM_THREADS=4")
endif()