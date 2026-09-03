cmake_minimum_required(VERSION 3.10)
project(ssbm VERSION 1.0.0 LANGUAGES CXX)

# --- standard setup ---------------------------------------------------------
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

# --- options ----------------------------------------------------------------
# Build the TBB parallel path (defines HAVE_TBB). Without it, the sequential
# path in SparseStereoBM.cpp is used.
option(USE_TBB "Use the TBB parallel path (defines HAVE_TBB)" OFF)
option(BUILD_TESTING "Build the test executables" ON)

# --- dependencies ------------------------------------------------------------
find_package(OpenCV REQUIRED)

# oneTBB is a private implementation dependency. Sequential builds and public
# consumers do not need its headers or libraries.
if(USE_TBB)
    find_package(TBB 2021 REQUIRED COMPONENTS tbb)
endif()

# --- library ------------------------------------------------------------------
set(SSBM_SIMD_SOURCES
    src/CpuFeatures.cpp
    src/SimdKernelsSSE.cpp
    src/SimdKernelsAVX.cpp
    src/SimdKernelsAVX2.cpp
    src/SimdKernelsAVX512.cpp)

string(TOLOWER "${CMAKE_SYSTEM_PROCESSOR}" SSBM_SYSTEM_PROCESSOR_LOWER)
if(NOT SSBM_SYSTEM_PROCESSOR_LOWER MATCHES "^(x86_64|amd64|x64|i[3-6]86)$")
    message(FATAL_ERROR "ssbm SIMD implementations currently require an x86 or x86-64 target")
endif()

include(CheckCXXCompilerFlag)
if(MSVC)
    check_cxx_compiler_flag("/arch:AVX" SSBM_COMPILER_HAS_AVX)
    check_cxx_compiler_flag("/arch:AVX2" SSBM_COMPILER_HAS_AVX2)
    check_cxx_compiler_flag("/arch:AVX512" SSBM_COMPILER_HAS_AVX512)
    if(NOT SSBM_COMPILER_HAS_AVX OR NOT SSBM_COMPILER_HAS_AVX2 OR NOT SSBM_COMPILER_HAS_AVX512)
        message(FATAL_ERROR "The compiler must support AVX, AVX2, and AVX-512 per-source code generation")
    endif()
    if(CMAKE_SIZEOF_VOID_P EQUAL 4)
        set_source_files_properties(src/SimdKernelsSSE.cpp PROPERTIES COMPILE_OPTIONS "/arch:SSE2")
    endif()
    set_source_files_properties(src/SimdKernelsAVX.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX")
    set_source_files_properties(src/SimdKernelsAVX2.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    set_source_files_properties(src/SimdKernelsAVX512.cpp PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
else()
    check_cxx_compiler_flag("-mavx" SSBM_COMPILER_HAS_AVX)
    check_cxx_compiler_flag("-mavx2" SSBM_COMPILER_HAS_AVX2)
    check_cxx_compiler_flag("-mavx2 -mavx512f -mavx512bw" SSBM_COMPILER_HAS_AVX512)
    if(NOT SSBM_COMPILER_HAS_AVX OR NOT SSBM_COMPILER_HAS_AVX2 OR NOT SSBM_COMPILER_HAS_AVX512)
        message(FATAL_ERROR "The compiler must support AVX, AVX2, and AVX-512BW per-source code generation")
    endif()
    set_source_files_properties(src/SimdKernelsSSE.cpp PROPERTIES COMPILE_OPTIONS "-msse2")
    set_source_files_properties(src/SimdKernelsAVX.cpp PROPERTIES COMPILE_OPTIONS "-mavx")
    set_source_files_properties(src/SimdKernelsAVX2.cpp PROPERTIES COMPILE_OPTIONS "-mavx2")
    set_source_files_properties(src/SimdKernelsAVX512.cpp PROPERTIES COMPILE_OPTIONS "-mavx2;-mavx512f;-mavx512bw")
endif()

add_library(ssbm STATIC src/SparseStereoBM.cpp ${SSBM_SIMD_SOURCES})
target_include_directories(ssbm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ssbm PUBLIC ${OpenCV_LIBS})
if(USE_TBB)
    target_link_libraries(ssbm PRIVATE TBB::tbb)
    target_compile_definitions(ssbm PRIVATE HAVE_TBB)
endif()

if(MSVC)
    target_compile_options(ssbm PRIVATE /W4)
else()
    target_compile_options(ssbm PRIVATE -Wall -Wextra)
endif()

# --- tests ---------------------------------------------------------------------
# test_sparse_stereo: deterministic synthetic stereo pair (271 keypoints,
#   SAD window 15, max disparity 120). Run modes via argv:
#     no args  -> base          "sub" -> subpixel
#     "x pre"  -> prefilter     "sub pre" -> subpixel + prefilter
# Expected outputs in tests/expected/<seq|tbb>_<mode>.txt (regenerate with
# tests/compare.sh if you intentionally change behavior).
# test_edge: invalid keypoint windows and coordinates (the original algorithm
#   could access memory outside the image; the library returns FLT_MAX).
if(BUILD_TESTING)
    enable_testing()
    find_package(Threads REQUIRED)

    add_executable(test_sparse_stereo tests/test.cpp)
    target_link_libraries(test_sparse_stereo PRIVATE ssbm)

    add_executable(test_edge tests/edge.cpp)
    target_link_libraries(test_edge PRIVATE ssbm)

    add_executable(test_simd_kernels tests/simd_kernels.cpp)
    target_include_directories(test_simd_kernels PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/src)
    target_link_libraries(test_simd_kernels PRIVATE ssbm)

    add_executable(test_concurrency tests/concurrency.cpp)
    target_link_libraries(test_concurrency PRIVATE ssbm Threads::Threads)

    if(USE_TBB)
        set(SSBM_VARIANT tbb)
    else()
        set(SSBM_VARIANT seq)
    endif()
    set(EXPECTED_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/expected)

    add_test(NAME stereo_base    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sparse_stereo> ${EXPECTED_DIR}/${SSBM_VARIANT}_base.txt)
    add_test(NAME stereo_sub     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sparse_stereo> ${EXPECTED_DIR}/${SSBM_VARIANT}_sub.txt sub)
    add_test(NAME stereo_pre     COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sparse_stereo> ${EXPECTED_DIR}/${SSBM_VARIANT}_pre.txt x pre)
    add_test(NAME stereo_sub_pre COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sparse_stereo> ${EXPECTED_DIR}/${SSBM_VARIANT}_sub_pre.txt sub pre)
    add_test(NAME edge           COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_edge> ${EXPECTED_DIR}/${SSBM_VARIANT}_edge.txt)

    add_test(NAME simd_kernels_auto COMMAND test_simd_kernels)
    add_test(NAME concurrency COMMAND test_concurrency)
    foreach(SSBM_LEVEL sse avx avx2 avx512)
        add_test(NAME simd_dispatch_${SSBM_LEVEL} COMMAND test_simd_kernels ${SSBM_LEVEL})
        set_tests_properties(simd_dispatch_${SSBM_LEVEL}
            PROPERTIES ENVIRONMENT "SSBM_SIMD=${SSBM_LEVEL}")
    endforeach()
endif()
