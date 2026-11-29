cmake_minimum_required(VERSION 3.10)
project(SparseStereoBM VERSION 1.0.0 LANGUAGES CXX)

# --- standard setup ---------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS ON)

# compile database for mcp-cpp / clangd
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- options ------------------------------------------------------------------
# Build the TBB parallel path (defines HAVE_TBB). Without it, the sequential
# path in SparseStereoBM.cpp is used.
option(USE_TBB "Use the TBB parallel path (defines HAVE_TBB)" OFF)
# Compile the AVX2 translation unit with -mavx2 (runtime dispatch selects the
# AVX2 kernels on AVX2 CPUs). With OFF the AVX2 TU is compiled without -mavx2
# and its #else fallback forwards everything to the SSE implementations.
option(USE_AVX2 "Compile the AVX2 kernels (runtime dispatch selects them on AVX2 CPUs)" ON)
# Compile the AVX-512 translation unit with -mavx512f -mavx512bw -mavx512vl
# (-mavx2 is included: AVX2 is a prerequisite of AVX512F on every shipping
# CPU, and the TU uses 256-bit AVX2 loads/stores). Runtime dispatch
# selects the AVX-512 kernels on AVX-512 CPUs. With OFF
# the AVX-512 TU is compiled without AVX-512 and its #else fallback forwards
# everything to the AVX2/SSE implementations.
option(USE_AVX512 "Compile the AVX-512 kernels (runtime dispatch selects them on AVX-512 CPUs)" ON)
# Compile-time A/B control: no environment lookup or variant branch in the hot loop.
set(SSBM_AVX512_SAD_VARIANT "FULL" CACHE STRING "AVX-512 SAD: LEGACY, TAILS or FULL")
set_property(CACHE SSBM_AVX512_SAD_VARIANT PROPERTY STRINGS LEGACY TAILS FULL)
if(SSBM_AVX512_SAD_VARIANT STREQUAL "LEGACY")
    set(SSBM_AVX512_SAD_ID 0)
elseif(SSBM_AVX512_SAD_VARIANT STREQUAL "TAILS")
    set(SSBM_AVX512_SAD_ID 1)
elseif(SSBM_AVX512_SAD_VARIANT STREQUAL "FULL")
    set(SSBM_AVX512_SAD_ID 2)
else()
    message(FATAL_ERROR "Invalid SSBM_AVX512_SAD_VARIANT: ${SSBM_AVX512_SAD_VARIANT}")
endif()
option(SSBM_SAD_SLIDING_AVX2 "Use sliding SAD for eight-candidate AVX2 partials" OFF)
option(SSBM_SAD_SLIDING_AVX512 "Use masked sliding SAD for AVX512 partials" ON)
option(SSBM_SAD_WIDE512 "Use 128-candidate tiles with FULL AVX512 SAD" ON)
option(SSBM_SAD_EXACT_AVX2 "Use all-count sliding SAD AVX2 partials" ON)
option(SSBM_SAD_FIXED512 "Specialize AVX512 SAD windows 15,17,21,31" OFF)
option(SSBM_FILTERED_SAD_AVX2 "Use bounded single-chunk AVX2 SAD on internal Sobel images" OFF)
option(SSBM_FILTERED_SAD_AVX512 "Use bounded single-chunk AVX512 SAD on internal Sobel images" OFF)
option(SSBM_MATCHER_SCRATCH "Use private stack-first scratch and remove redundant SAD clears" OFF)
option(SSBM_REVERSE_MINIMUM "Use equivalent strict final-candidate reverse reduction" ON)
option(SSBM_MATCHER_PROFILE "Enable diagnostic sequential stage timers (not for performance comparisons)" OFF)
option(SSBM_SUBPIXEL_SSE2_REGISTER "Use seven deferred-reduction SSE2 subpixel accumulators" ON)
option(SSBM_SUBPIXEL_AVX2_REGISTER "Use seven deferred-reduction AVX2 subpixel accumulators" ON)
set(SSBM_SUBPIXEL_AVX512_VARIANT "PAIR" CACHE STRING "AVX512 subpixel: LEGACY, REGISTER or PAIR")
set_property(CACHE SSBM_SUBPIXEL_AVX512_VARIANT PROPERTY STRINGS LEGACY REGISTER PAIR)
if(SSBM_SUBPIXEL_AVX512_VARIANT STREQUAL "LEGACY")
    set(SSBM_SUBPIXEL_AVX512_ID 0)
elseif(SSBM_SUBPIXEL_AVX512_VARIANT STREQUAL "REGISTER")
    set(SSBM_SUBPIXEL_AVX512_ID 1)
elseif(SSBM_SUBPIXEL_AVX512_VARIANT STREQUAL "PAIR")
    set(SSBM_SUBPIXEL_AVX512_ID 2)
else()
    message(FATAL_ERROR "Invalid SSBM_SUBPIXEL_AVX512_VARIANT")
endif()
option(SSBM_SOBEL_AVX2_PACK "Use full-width AVX2 Sobel packing" ON)
option(SSBM_SOBEL_AVX512_NARROW "Use AVX512 Sobel clamp and narrow" ON)
option(BUILD_TESTING "Build the test executables" ON)

# --- dependencies -------------------------------------------------------------
find_package(OpenCV REQUIRED)

# SparseStereoBM.h includes the TBB headers unconditionally, and the inline
# code they pull in references libtbb symbols even in the sequential build,
# so TBB is linked whenever available (REQUIRED when USE_TBB=ON).
find_package(TBB QUIET)
if(USE_TBB AND NOT TBB_FOUND)
    message(FATAL_ERROR "TBB is required when USE_TBB=ON (install libtbb-dev)")
endif()

# --- library --------------------------------------------------------------------
set(LIB_SOURCES
    src/SparseStereoBM.cpp
    src/CpuFeatures.cpp
    src/SparseStereoBM_SSE.cpp
    src/SparseStereoBM_AVX2.cpp
    src/SparseStereoBM_AVX512.cpp
)

add_library(SparseStereoBM SHARED ${LIB_SOURCES})
target_compile_definitions(SparseStereoBM PUBLIC
    SSBM_SAD_SLIDING_AVX2=$<BOOL:${SSBM_SAD_SLIDING_AVX2}>
    SSBM_SAD_SLIDING_AVX512=$<BOOL:${SSBM_SAD_SLIDING_AVX512}>
    SSBM_SAD_WIDE512=$<BOOL:${SSBM_SAD_WIDE512}>
    SSBM_SAD_EXACT_AVX2=$<BOOL:${SSBM_SAD_EXACT_AVX2}>
    SSBM_SAD_FIXED512=$<BOOL:${SSBM_SAD_FIXED512}>
    SSBM_FILTERED_SAD_AVX2=$<BOOL:${SSBM_FILTERED_SAD_AVX2}>
    SSBM_FILTERED_SAD_AVX512=$<BOOL:${SSBM_FILTERED_SAD_AVX512}>
    SSBM_MATCHER_SCRATCH=$<BOOL:${SSBM_MATCHER_SCRATCH}>
    SSBM_REVERSE_MINIMUM=$<BOOL:${SSBM_REVERSE_MINIMUM}>
    SSBM_MATCHER_PROFILE=$<BOOL:${SSBM_MATCHER_PROFILE}>
    SSBM_SUBPIXEL_SSE2_REGISTER=$<BOOL:${SSBM_SUBPIXEL_SSE2_REGISTER}>
    SSBM_SUBPIXEL_AVX2_REGISTER=$<BOOL:${SSBM_SUBPIXEL_AVX2_REGISTER}>
    SSBM_SUBPIXEL_AVX512_ID=${SSBM_SUBPIXEL_AVX512_ID}
    SSBM_SOBEL_AVX2_PACK=$<BOOL:${SSBM_SOBEL_AVX2_PACK}>
    SSBM_SOBEL_AVX512_NARROW=$<BOOL:${SSBM_SOBEL_AVX512_NARROW}>)
target_include_directories(SparseStereoBM PUBLIC
    ${CMAKE_CURRENT_SOURCE_DIR}/include
    ${OpenCV_INCLUDE_DIRS})
target_link_libraries(SparseStereoBM PUBLIC ${OpenCV_LIBS})
if(TBB_FOUND)
    target_link_libraries(SparseStereoBM PUBLIC TBB::tbb)
endif()
if(USE_TBB)
    target_compile_definitions(SparseStereoBM PUBLIC HAVE_TBB)
endif()

if(MSVC)
    target_compile_options(SparseStereoBM PRIVATE /W4)
else()
    target_compile_options(SparseStereoBM PRIVATE -Wall -Wextra)
endif()

# The AVX2 translation unit is compiled with AVX2 enabled (per-TU flag only,
# so no other part of the build requires the AVX2 target); at runtime the
# kernels are selected via a CPUID check (cpuHasAVX2) and fall back to the
# SSE implementations on CPUs without AVX2. With USE_AVX2=OFF the AVX2
# translation unit is compiled without AVX2 and its #else fallback forwards
# everything to the SSE implementations (all-SSE build).
if(USE_AVX2)
    # Exposed to the public interface so benchmarks can report whether the
    # _AVX2 entry points contain real AVX2 code or forward to the SSE ones.
    target_compile_definitions(SparseStereoBM PUBLIC SSBM_USE_AVX2)
endif()
if(USE_AVX512)
    # Same for the _AVX512 entry points.
    target_compile_definitions(SparseStereoBM PUBLIC SSBM_USE_AVX512 SSBM_AVX512_SAD_VARIANT=${SSBM_AVX512_SAD_ID})
endif()
if(MSVC)
    if(USE_AVX2)
        set_source_files_properties(src/SparseStereoBM_AVX2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
    if(USE_AVX512)
        set_source_files_properties(src/SparseStereoBM_AVX512.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX512") # implies /arch:AVX2
    endif()
else()
    if(USE_AVX2)
        set_source_files_properties(src/SparseStereoBM_AVX2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2")
    endif()
    if(USE_AVX512)
        set_source_files_properties(src/SparseStereoBM_AVX512.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512bw;-mavx512vl;-mavx2")
    endif()
endif()

# --- tools ------------------------------------------------------------------------
# ssbm_visualize: visualizes the SSBM pipeline on a synthetic stereo pair
# (input image + sub-pixel-shifted copy): Sobel prefilter, Harris corners,
# sample correlation with sequential / SSE / AVX2 / AVX-512 kernels compared,
# stereo pair drawn with match lines. See the source file header for usage.
add_executable(ssbm_visualize src/ssbm_visualize.cpp)
target_link_libraries(ssbm_visualize PRIVATE SparseStereoBM)

# --- tests -----------------------------------------------------------------------
# test_sparse_stereo: deterministic synthetic stereo pair (271 keypoints,
#   SAD window 15, max disparity 120). Run modes via argv:
#     no args  -> base          "sub" -> subpixel
#     "x pre"  -> prefilter     "sub pre" -> subpixel + prefilter
# test_edge: keypoints with x < SADWindowSize/2 (the original algorithm
#   segfaults here; the library returns FLT_MAX for those points).
# test_sad31: same scene as test_sparse_stereo with SADWindowSize=31 and 17
#   (exercises the u16-overflow flush path of computeSADvector). Expected
#   outputs are generated by tests/sad31_oracle.cpp, an independent scalar
#   full-window reference (NOT from the library output).
# test_flush_repro: regression scenarios for the fixed SAD flush/final-copy
#   bug (lost rows carried the only matching cue); expects disparity 20.
# Expected outputs in tests/expected/<seq|tbb>_<mode>.txt (regenerate with
# tests/compare.sh if you intentionally change behavior).
if(BUILD_TESTING)
    enable_testing()

    add_executable(simd_baseline tests/simd_baseline.cpp)
    target_link_libraries(simd_baseline PRIVATE SparseStereoBM)
    add_test(NAME simd_baseline COMMAND simd_baseline)

    add_executable(test_sparse_stereo tests/test.cpp)
    target_link_libraries(test_sparse_stereo PRIVATE SparseStereoBM)

    add_executable(test_edge tests/edge.cpp)
    target_link_libraries(test_edge PRIVATE SparseStereoBM)

    add_executable(test_sad31 tests/test_sad31.cpp)
    target_link_libraries(test_sad31 PRIVATE SparseStereoBM)

    add_executable(test_flush_repro tests/test_flush_repro.cpp)
    target_link_libraries(test_flush_repro PRIVATE SparseStereoBM)

    # Independent scalar oracle for expected stereo and SAD-window outputs.
    # Generate candidates from the oracle, never from the production binary.
    add_executable(sad31_oracle tests/sad31_oracle.cpp)
    target_include_directories(sad31_oracle PRIVATE ${OpenCV_INCLUDE_DIRS})
    target_link_libraries(sad31_oracle PRIVATE ${OpenCV_LIBS})

    # Benchmarks (not part of ctest): bench_kernels A/Bs the SSE and AVX2
    # kernels inside one binary; bench_pipeline measures the full operator()
    # and is meant to be compared across USE_AVX2=ON / USE_AVX2=OFF builds.
    add_executable(bench_kernels tests/bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE SparseStereoBM)

    add_executable(bench_pipeline tests/bench_pipeline.cpp)
    target_link_libraries(bench_pipeline PRIVATE SparseStereoBM)

    # bench_sad: SAD-vector cost over 1000 random keypoints (640x480) as a
    # function of nDisparities {64, 80, ..., 240}; compare the same binary
    # across the seq / tbb builds (sequential vs parallel variant).
    add_executable(bench_sad tests/bench_sad.cpp)
    target_link_libraries(bench_sad PRIVATE SparseStereoBM)

    # bench_sad_kernels: A/B of computeSADvector (SSE) vs computeSADvector_AVX2
    # over all 1000 keypoints for each nDisparities (forward pass only).
    add_executable(bench_sad_kernels tests/bench_sad_kernels.cpp)
    target_link_libraries(bench_sad_kernels PRIVATE SparseStereoBM)

    # bench_avx512: A/B of the SSE vs AVX2 vs AVX-512 variants of the three
    # SIMD kernels (computeSADvector / computeSubpixelDisparity /
    # prefilterXSobel) over 1000 synthetic keypoints, plus the full
    # sampleCorrelationSAD matcher (SSE vs AVX512). Intended for the
    # USE_AVX512=ON build; with USE_AVX512=OFF the AVX512 column forwards to
    # AVX2 (1.00x sanity check).
    add_executable(bench_avx512 tests/bench_avx512.cpp)
    target_link_libraries(bench_avx512 PRIVATE SparseStereoBM)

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
    add_test(NAME sad31          COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sad31> ${EXPECTED_DIR}/${SSBM_VARIANT}_sad31.txt)
    add_test(NAME sad31_sub      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sad31> ${EXPECTED_DIR}/${SSBM_VARIANT}_sad31_sub.txt 31 sub)
    add_test(NAME sad17          COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sad31> ${EXPECTED_DIR}/${SSBM_VARIANT}_sad17.txt 17)
    add_test(NAME sad17_sub      COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_sad31> ${EXPECTED_DIR}/${SSBM_VARIANT}_sad17_sub.txt 17 sub)
    add_test(NAME flush_repro    COMMAND ${CMAKE_CURRENT_SOURCE_DIR}/tests/compare.sh
                $<TARGET_FILE:test_flush_repro> ${EXPECTED_DIR}/${SSBM_VARIANT}_flush_repro.txt)
endif()
