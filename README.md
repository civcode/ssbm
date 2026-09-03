# ssbm — Sparse Stereo Block Matching (C++ library)

Sparse stereo matching via block matching (SAD over keypoint neighborhoods) with
optional TBB parallelization, sub-pixel disparity refinement, Sobel prefiltering
and 3D reprojection. This is the memory-improved version of the algorithm:

- no per-keypoint `malloc`/`free` — scratch SAD buffers are allocated once per
  parallel body / run and reused
- no spin-mutex in the TBB hot path (ranges write disjoint disparity indices)
- edge-case fix: keypoints with `x < SADWindowSize/2` previously caused
  `malloc(negative)` → segfault; they now get `FLT_MAX` (invalid) disparity
- OpenCV 4 compat (`CV_CAST_8U` redefined) and TBB ≥ 2020 compat
  (`tbb::task_scheduler_init` removed)
- AVX2 variants of the three SIMD kernels (`computeSADvector`,
  `computeSubpixelDisparity`, `prefilterXSobel`) in
  `src/SparseStereoBM_AVX2.cpp`, selected at runtime via a CPUID check
  (`mycv::cpuHasAVX2()`). The AVX2 kernels are bit-exact with the SSE
  versions, and the SSE path is used on CPUs without AVX2 (and when the
  library is built without `-mavx2`), so outputs never change.

## Layout

```
ssbm-final/
├── CMakeLists.txt
├── README.md
├── .gitignore
├── include/
│   └── SparseStereoBM.h      # public header (namespace mycv)
├── src/
│   ├── SparseStereoBM.cpp        # SSE kernels + matching logic
│   └── SparseStereoBM_AVX2.cpp   # AVX2 kernels (compiled with -mavx2)
└── tests/
    ├── test.cpp              # deterministic synthetic stereo pair, 271 keypoints
    ├── edge.cpp              # negative-drange edge case
    ├── compare.sh            # runs a test binary and diffs stdout vs expected
    └── expected/             # reference outputs, one file per build/mode combo
        ├── seq_base.txt  seq_sub.txt  seq_pre.txt  seq_sub_pre.txt  seq_edge.txt
        └── tbb_base.txt  tbb_sub.txt  tbb_pre.txt  tbb_sub_pre.txt  tbb_edge.txt
```

## Requirements

- CMake ≥ 3.10, a C++14 compiler
- OpenCV 3 or 4 (dev packages)
- TBB (libtbb-dev) — required for `USE_TBB=ON`; also linked in the sequential
  build because the header includes TBB headers unconditionally

The AVX2 translation unit is compiled with `-mavx2` (MSVC: `/arch:AVX2`);
no other part of the build requires the AVX2 target, so the library works on
non-AVX2 CPUs — the runtime CPUID check simply selects the SSE kernels there.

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
cd build_seq && ctest          # 5 tests: base/sub/prefilter/sub+prefilter + edge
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

Note: the test binary takes `argv[1]` ("sub") and `argv[2]` ("pre") separately,
so prefilter-only runs need a dummy first argument (`x pre`).

## Known pre-existing issues (behavior preserved on purpose)

- **Prefilter ignored in the sequential build.** In `operator()`, the
  `#ifdef HAVE_TBB` branch passes the prefiltered images to
  `sampleCorrelationSAD_SSE`, but the `#else` branch passes the raw images, so
  the `prefilter` flag has no effect without TBB. Fixing it changes the
  sequential subpixel+prefilter results and would break the reference outputs,
  so it is left as a deliberate, separate change.
- The unused `SampleCorrelationMutex` static member is kept (harmless).

## Provenance

Derived from `Sparse_stereo_BM_CMake_improved/` (library sources) and the
verification harness from `ssbm/harness/` (test sources + reference outputs).
The original algorithm (pre-memory-improvements) is kept for reference in
`ssbm/orig_fixed/`.
