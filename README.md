# ssbm — Sparse Stereo Block Matching (C++ library)

Sparse stereo matching via block matching (SAD over keypoint neighborhoods) with
optional TBB parallelization, sub-pixel disparity refinement, Sobel prefiltering
and 3D reprojection. The hot SAD and Sobel kernels have runtime-dispatched SSE2,
AVX, AVX2 and AVX-512BW implementations:

- CPUID plus XGETBV checks select the fastest implementation that both the CPU
  and operating system can safely execute
- each ISA implementation is compiled in its own translation unit, so the
  baseline code does not require AVX and remains safe on older x86-64 CPUs
- AVX uses VEX-encoded 128-bit integer operations (AVX itself has no 256-bit
  integer arithmetic); AVX2 uses 256-bit operations and AVX-512BW uses 512-bit
  operations and masked tails
- the existing SSE path remains available; set `SSBM_SIMD` to `sse`, `avx`,
  `avx2`, or `avx512` to cap dispatch for testing and benchmarking

The TBB path uses the current oneTBB interfaces and keeps TBB out of the public
header:

- `oneapi::tbb::parallel_for`, `blocked_range<std::size_t>` and a lambda replace
  the legacy public body class and `tbb::` includes
- `enumerable_thread_specific` gives each participating worker one reusable set
  of SAD scratch buffers, independent of range splitting
- each task writes a disjoint output index, so no spin mutex is required
- oneTBB is an implementation-only dependency when `USE_TBB=ON`; sequential
  builds and downstream users do not need TBB headers

Memory management and safety improvements include:

- the sequential path allocates SAD scratch storage once per call; the parallel
  path allocates it once per participating worker, rather than per keypoint or
  per split range
- the fixed 56-element subpixel workspace uses `std::array`, avoiding a heap
  allocation
- correlation logic is shared by sequential and parallel execution, keeping
  allocation and bounds behavior consistent
- result vectors are sized once and populated by index rather than repeatedly
  growing with `push_back`
- invalid, non-finite, and out-of-image keypoints return `FLT_MAX` without
  entering SIMD pointer arithmetic
- SAD overflow calculations use 64-bit arithmetic

## Layout

```
ssbm-master/
├── CMakeLists.txt
├── README.md
├── .gitignore
├── include/
│   └── SparseStereoBM.h      # public header (namespace mycv)
├── src/
│   ├── SparseStereoBM.cpp    # algorithm and runtime-selected entry points
│   ├── CpuFeatures.cpp       # CPUID/XGETBV selection
│   ├── SimdKernels.h         # private SIMD interface
│   ├── SimdKernelsSSE.cpp
│   ├── SimdKernelsAVX.cpp
│   ├── SimdKernelsAVX2.cpp
│   └── SimdKernelsAVX512.cpp
└── tests/
    ├── test.cpp              # deterministic synthetic stereo pair, 271 keypoints
    ├── edge.cpp              # invalid coordinate/window safety tests
    ├── concurrency.cpp       # concurrent-call and empty-result tests
    ├── simd_kernels.cpp      # cross-ISA equivalence and dispatch tests
    ├── compare.sh            # runs a test binary and diffs stdout vs expected
    └── expected/             # reference outputs, one file per build/mode combo
        ├── seq_base.txt  seq_sub.txt  seq_pre.txt  seq_sub_pre.txt  seq_edge.txt
        └── tbb_base.txt  tbb_sub.txt  tbb_pre.txt  tbb_sub_pre.txt  tbb_edge.txt
```

## Requirements

- CMake ≥ 3.10, a C++14 compiler
- OpenCV 3 or 4 (dev packages)
- an x86/x86-64 compiler capable of per-file AVX, AVX2 and AVX-512BW code
  generation (the resulting binary does not require those features at runtime)
- oneTBB 2021 or newer — required only for `USE_TBB=ON`

## Build

```sh
# sequential build (default)
cmake -S . -B build_seq
cmake --build build_seq -j

# TBB parallel build
cmake -S . -B build_tbb -DUSE_TBB=ON
cmake --build build_tbb -j
```

## Tests

```sh
cd build_seq && ctest          # algorithm, cross-ISA, dispatch and edge tests
cd ../build_tbb && ctest       # same tests against the TBB build
```

Each test runs the corresponding binary and diffs its output against the
matching file in `tests/expected/` (the `seq_*` files for the sequential build,
`tbb_*` for the TBB build). Manual run:

```sh
./build_seq/test_sparse_stereo                > out.txt   # base
./build_seq/test_sparse_stereo sub            > out.txt   # subpixel
./build_seq/test_sparse_stereo x pre          > out.txt   # prefilter only
./build_seq/test_sparse_stereo sub pre        > out.txt   # subpixel + prefilter
diff out.txt tests/expected/seq_base.txt      # (pick the matching file)
```

Inspect or cap the runtime selection:

```sh
# SparseStereoBM::simdImplementation() returns: sse, avx, avx2, or avx512
SSBM_SIMD=sse ./build_seq/test_sparse_stereo
SSBM_SIMD=avx2 ./build_seq/test_sparse_stereo
```

An unavailable forced level is ignored and dispatch safely falls back to the
fastest supported implementation. Selection is cached on first use.

`SparseStereoBM::operator()` can be called concurrently on one initialized
matcher because each invocation owns its output and scratch state. Do not call
`init()` concurrently with matching operations.

Note: the test binary takes `argv[1]` ("sub") and `argv[2]` ("pre") separately,
so prefilter-only runs need a dummy first argument (`x pre`).

## Known pre-existing issues (behavior preserved on purpose)

- **Prefilter ignored in the sequential build.** In `operator()`, the
  `#ifdef HAVE_TBB` branch passes the prefiltered images to the parallel
  correlation path, but the `#else` branch passes the raw images, so
  the `prefilter` flag has no effect without TBB. Fixing it changes the
  sequential subpixel+prefilter results and would break the reference outputs,
  so it is left as a deliberate, separate change.

## Provenance

Derived from the original Sparse Stereo BM library sources and verification
harness.
