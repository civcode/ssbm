cmake_minimum_required(VERSION 3.10)
project(ssbm VERSION 1.0.0 LANGUAGES CXX)

# --- standard setup ---------------------------------------------------------
set(CMAKE_CXX_STANDARD 14)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# --- options ----------------------------------------------------------------
# Build the TBB parallel path (defines HAVE_TBB). Without it, the sequential
# path in SparseStereoBM.cpp is used.
option(USE_TBB "Use the TBB parallel path (defines HAVE_TBB)" OFF)
option(USE_AVX2 "Compile the AVX2 kernels (runtime dispatch selects them on AVX2 CPUs)" ON)
option(BUILD_TESTING "Build the test executables" ON)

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
add_library(ssbm STATIC src/SparseStereoBM.cpp src/SparseStereoBM_AVX2.cpp)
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

if(MSVC)
    target_compile_options(ssbm PRIVATE /W4)
else()
    target_compile_options(ssbm PRIVATE -Wall -Wextra)
endif()

# The AVX2 translation unit is compiled with AVX2 enabled; at runtime the
# kernels are selected via a CPUID check (cpuHasAVX2) and fall back to the
# SSE implementations on CPUs without AVX2. With USE_AVX2=OFF the AVX2
# translation unit is compiled without AVX2 and its #else fallback forwards
# everything to the SSE implementations (all-SSE build).
if(MSVC)
    if(USE_AVX2)
        set_source_files_properties(src/SparseStereoBM_AVX2.cpp
            PROPERTIES COMPILE_OPTIONS "/arch:AVX2")
    endif()
else()
    if(USE_AVX2)
        set_source_files_properties(src/SparseStereoBM_AVX2.cpp
            PROPERTIES COMPILE_OPTIONS "-mavx2")
    endif()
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

    # Benchmarks (not part of ctest): bench_kernels A/Bs the SSE and AVX2
    # kernels inside one binary; bench_pipeline measures the full operator()
    # and is meant to be compared across USE_AVX2=ON / USE_AVX2=OFF builds.
    add_executable(bench_kernels tests/bench_kernels.cpp)
    target_link_libraries(bench_kernels PRIVATE ssbm)

    add_executable(bench_pipeline tests/bench_pipeline.cpp)
    target_link_libraries(bench_pipeline PRIVATE ssbm)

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
endif()
