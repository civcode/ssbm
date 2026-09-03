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

# Force the runtime SIMD backend instead of auto-detecting at startup.
# The SSE2 backend is always compiled; avx2/avx512 are only selectable if the
# compiler check below passed. See docs/SIMD-EXTENSION-CONCEPT.md.
set(SSBM_FORCE_SIMD "auto" CACHE STRING "Force the SIMD backend (auto|sse2|avx2|avx512)")
set_property(CACHE SSBM_FORCE_SIMD PROPERTY STRINGS auto sse2 avx2 avx512)

# --- dependencies ------------------------------------------------------------
find_package(OpenCV REQUIRED)

# SparseStereoBM.h includes the TBB headers unconditionally, and the inline
# code they pull in references libtbb symbols even in the sequential build,
# so TBB is linked whenever available (REQUIRED when USE_TBB=ON).
find_package(TBB QUIET)
if(USE_TBB AND NOT TBB_FOUND)
    message(FATAL_ERROR "TBB is required when USE_TBB=ON (install libtbb-dev)")
endif()

# --- library ------------------------------------------------------------------

# --- SIMD backend detection ----------------------------------------------------
# The kernels are compiled as separate translation units per ISA:
#   src/simd/sad_sse2.cpp / prefilter_sse2.cpp   -msse4.1   (reference, always built)
#   src/simd/sad_avx2.cpp   / prefilter_avx2.cpp  -mavx2
#   src/simd/sad_avx512.cpp / prefilter_avx512.cpp -mavx512f/cd/bw/vl
# Runtime CPUID dispatch (src/simd/dispatch.cpp) picks the widest compiled-in
# backend the CPU supports; SSBM_SIMD=sse2|avx2|avx512 overrides at runtime.

if(MSVC)
    # MSVC: per-source /arch flags; AVX2 since VS 2015, AVX-512 since 15.9.
    set(SSBM_HAVE_AVX2 TRUE)
    if(MSVC_VERSION GREATER_EQUAL 1914)
        set(SSBM_HAVE_AVX512 TRUE)
    endif()
else()
    include(CheckCXXSourceCompiles)
    # check_cxx_source_compiles does not honor CMAKE_REQUIRED_FLAGS, so pass
    # the -m flags through CMAKE_CXX_FLAGS for the try_compile
    function(ssbm_check_compiler_feature var flag source)
        set(CMAKE_SAVE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
        set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} ${flag}")
        check_cxx_source_compiles("${source}" SSBM_TMP_HAS_FEATURE)
        set(CMAKE_CXX_FLAGS "${CMAKE_SAVE_CXX_FLAGS}")
        set(${var} ${SSBM_TMP_HAS_FEATURE} PARENT_SCOPE)
    endfunction()
    ssbm_check_compiler_feature(SSBM_HAVE_AVX2 "-mavx2"
        "#include <immintrin.h>\nint main(){__m256i v=_mm256_setzero_si256();return _mm256_testz_si256(v,v);}")
    ssbm_check_compiler_feature(SSBM_HAVE_AVX512 "-mavx512f -mavx512cd -mavx512bw -mavx512vl"
        "#include <immintrin.h>\nint main(){__m512i v=_mm512_setzero_si512();v=_mm512_abs_epi8(v,v);return _mm512_testz_si512(v,v);}")
endif()
message(STATUS "ssbm SIMD backends: sse2 (always) | avx2: ${SSBM_HAVE_AVX2} | avx512: ${SSBM_HAVE_AVX512}")

set(SSBM_SIMD_SOURCES
    src/simd/dispatch.cpp
    src/simd/sad_sse2.cpp
    src/simd/prefilter_sse2.cpp)
if(SSBM_HAVE_AVX2)
    list(APPEND SSBM_SIMD_SOURCES src/simd/sad_avx2.cpp src/simd/prefilter_avx2.cpp)
endif()
if(SSBM_HAVE_AVX512)
    list(APPEND SSBM_SIMD_SOURCES src/simd/sad_avx512.cpp src/simd/prefilter_avx512.cpp)
endif()

add_library(ssbm STATIC src/SparseStereoBM.cpp ${SSBM_SIMD_SOURCES})
target_include_directories(ssbm PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(ssbm PUBLIC ${OpenCV_LIBS})
if(TBB_FOUND)
    target_link_libraries(ssbm PUBLIC TBB::tbb)
endif()
if(USE_TBB)
    target_compile_definitions(ssbm PUBLIC HAVE_TBB)
endif()

# per-ISA compiler flags for the backend translation units
if(NOT MSVC)
    # the subpixel kernel uses _mm_sad_epu8 (SSE4.1)
    set_source_files_properties(src/simd/sad_sse2.cpp PROPERTIES COMPILE_OPTIONS "-msse4.1")
    if(SSBM_HAVE_AVX2)
        set_source_files_properties(src/simd/sad_avx2.cpp src/simd/prefilter_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2")
        target_compile_definitions(ssbm PRIVATE SSBM_HAVE_AVX2)
    endif()
    if(SSBM_HAVE_AVX512)
        set_source_files_properties(src/simd/sad_avx512.cpp src/simd/prefilter_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512cd;-mavx512bw;-mavx512vl")
        target_compile_definitions(ssbm PRIVATE SSBM_HAVE_AVX512)
    endif()
else()
    if(SSBM_HAVE_AVX2)
        set_source_files_properties(src/simd/sad_avx2.cpp src/simd/prefilter_avx2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
        target_compile_definitions(ssbm PRIVATE SSBM_HAVE_AVX2)
    endif()
    if(SSBM_HAVE_AVX512)
        set_source_files_properties(src/simd/sad_avx512.cpp src/simd/prefilter_avx512.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX512")
        target_compile_definitions(ssbm PRIVATE SSBM_HAVE_AVX512)
    endif()
endif()

if(SSBM_FORCE_SIMD STREQUAL "sse2")
    target_compile_definitions(ssbm PRIVATE SSBM_FORCE_SIMD_SSE2)
elseif(SSBM_FORCE_SIMD STREQUAL "avx2")
    if(NOT SSBM_HAVE_AVX2)
        message(WARNING "SSBM_FORCE_SIMD=avx2 but the avx2 backend is not compiled in; ignoring")
    endif()
    target_compile_definitions(ssbm PRIVATE SSBM_FORCE_SIMD_AVX2)
elseif(SSBM_FORCE_SIMD STREQUAL "avx512")
    if(NOT SSBM_HAVE_AVX512)
        message(WARNING "SSBM_FORCE_SIMD=avx512 but the avx512 backend is not compiled in; ignoring")
    endif()
    target_compile_definitions(ssbm PRIVATE SSBM_FORCE_SIMD_AVX512)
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
# test_edge: keypoints with x < SADWindowSize/2 (the original algorithm
#   segfaults here; the library returns FLT_MAX for those points).
if(BUILD_TESTING)
    enable_testing()

    add_executable(test_sparse_stereo tests/test.cpp)
    target_link_libraries(test_sparse_stereo PRIVATE ssbm)

    add_executable(test_edge tests/edge.cpp)
    target_link_libraries(test_edge PRIVATE ssbm)

    # SIMD backend benchmark (manual run, prints a per-backend timing table):
    #   ./test_bench [iterations]
    add_executable(test_bench tests/bench.cpp)
    target_link_libraries(test_bench PRIVATE ssbm)

    if(USE_TBB)
        set(SSBM_VARIANT tbb)
    else()
        set(SSBM_VARIANT seq)
    endif()
    set(EXPECTED_DIR ${CMAKE_CURRENT_SOURCE_DIR}/tests/expected)

    # Cross-backend equivalence: every backend that is compiled in AND
    # supported by this CPU must produce byte-identical output to the SSE2
    # reference in all run modes. Skips gracefully where unavailable.
    add_test(NAME simd_equivalence COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/backend_equivalence.sh
                $<TARGET_FILE:test_sparse_stereo>)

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
endif()
