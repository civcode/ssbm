# ssbm — Sparse Stereo Block Matching (C++ library)

Sparse stereo matching via block matching (SAD over keypoint neighborhoods) with
optional TBB parallelization, sub-pixel disparity refinement, Sobel prefiltering
and 3D reprojection. This is the memory-improved version of the algorithm:

- no per-keypoint `malloc`/`free` — scratch SAD buffers are allocated once per
  parallel body / run and reused
- no spin-mutex in the TBB hot path (ranges write disjoint disparity indices)
- edge-case fix: keypoints with `x < SADWindowSize/2` previously caused
  `malloc(negative)` → segfault; they now get `FLT_MAX` (invalid) disparity
- SAD flush/final-copy fix: with `SADWindowSize >= 17` the u16 SAD
  accumulator overflows and is flushed to the u32 buffer every 8/16/24 rows;
  the rows accumulated *after the last flush* used to be silently dropped
  (the final copy was skipped whenever a flush had occurred). The residual is
  now added to the flushed partial sums, so the full-window SAD is exact for
  any window size (regression tests: `test_sad31`, `test_flush_repro`).
  **Changelog note:** results for `SADWindowSize >= 17` *change* versus
  pre-fix versions (that is the point of the fix); results for
  `SADWindowSize <= 15` are bit-identical to before
- OpenCV 4 compat (`CV_CAST_8U` redefined) and TBB ≥ 2020 compat
  (`tbb::task_scheduler_init` removed)
- AVX2 variants of the three SIMD kernels (`computeSADvector`,
  `computeSubpixelDisparity`, `prefilterXSobel`) in
  `src/SparseStereoBM_AVX2.cpp`, selected at runtime via a CPUID check
  (`mycv::cpuHasAVX2()`). The AVX2 kernels use the same matching contract as SSE2, with runtime
  fallback on unsupported CPUs. Milestone D intentionally corrects several
  historical results across all backends.

## Approved matcher semantics (milestone D)

- Integer disparity candidates are exactly 0 through `nDisparities-1`, clipped by the image footprint; the constructor still accepts positive multiples of 8. SIMD uses complete 16-wide tiles and a safe exact 1..15 candidate remainder. Fractional refinement retains the existing quarter-pixel offsets around the integer winner.
- A maximal equal-cost plateau is one local minimum if each existing neighbor has a strictly larger cost. Completely flat curves (including a singleton) are invalid. The two cheapest distinct minima are selected by (cost,index); lower index wins ties. The existing reverse check must return the original feature index.
- A second distinct minimum within a strict 15% relative cost difference triggers the reverse consistency check. Equal zero-cost minima also trigger it; a unique zero-cost minimum does not. `UNIQUENESS_RATIO` is a percentage, not a multiplier.
- Subpixel minimum selection uses full 32-bit costs (max 32*32*255=261120). The public 56-word scratch remains ABI-compatible: seven low-16-bit costs at offsets 8*i, zero elsewhere, not a full-precision cost API. LEGACY subpixel options are now legacy only for widths <=16; larger widths always use corrected register reductions. Use the pre-D revision for exact historical behavior.
- Sobel uses the actual fourth row for both scalar and SIMD paths; normal ftzero=31 yields 0..62. Historical byte-cap behavior for nonstandard ftzero>127 is unchanged. Both sequential and TBB match the filtered images when prefiltering is requested.

These are intentional result changes, not bit-exact performance-only changes. The independent reference in tests/MatchingOracle.h and tests/sad31_oracle.cpp defines expected outputs. Golden files were migrated from that oracle after workstation comparisons across sequential, SSE-only and TBB builds; see `.ai/reports/report-0004.md`. Never derive new goldens from the library under test.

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
│   ├── SparseStereoBM_AVX2.cpp   # AVX2 kernels (compiled with -mavx2)
│   ├── SparseStereoBM_AVX512.cpp # AVX-512 kernels (compiled with -mavx512*)
│   └── ssbm_visualize.cpp        # stereo-visualization tool (see below)
├── sample.jpg                    # demo image (OpenCV test photo, 512x512)
├── sample.png                    # alternative synthetic demo image
└── tests/
    ├── test.cpp              # deterministic synthetic stereo pair, 271 keypoints
    ├── edge.cpp              # negative-drange edge case
    ├── test_sad31.cpp        # SADWindowSize 31/17 flush-path regression test
    ├── sad31_oracle.cpp      # independent scalar full-window reference (oracle)
    ├── test_flush_repro.cpp  # end-to-end regression for the SAD flush bug
    ├── bench_kernels.cpp     # SSE vs AVX2 kernel A/B benchmark
    ├── bench_pipeline.cpp    # full operator() end-to-end benchmark
    ├── bench_sad.cpp         # SAD-vector cost vs nDisparities (1000 random kpts)
    ├── bench_sad_kernels.cpp # SSE vs AVX2 computeSADvector over all 1000 kpts
    ├── compare.sh            # runs a test binary and diffs stdout vs expected
    ├── run_bench.sh          # builds all four configs and runs the bench suite
    └── expected/             # reference outputs, one file per build/mode combo
        ├── {seq,tbb}_base.txt  {seq,tbb}_sub.txt  {seq,tbb}_pre.txt
        ├── {seq,tbb}_sub_pre.txt  {seq,tbb}_edge.txt
        ├── {seq,tbb}_sad31.txt  {seq,tbb}_sad31_sub.txt
        ├── {seq,tbb}_sad17.txt  {seq,tbb}_sad17_sub.txt
        └── {seq,tbb}_flush_repro.txt
```

## Requirements

- CMake ≥ 3.10, a C++17 compiler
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
cd build_seq && ctest          # 11 tests
cd ../build_tbb && ctest       # same tests against the TBB build
```

| ctest name | test | what it covers |
|---|---|---|
| `stereo_base` `stereo_sub` `stereo_pre` `stereo_sub_pre` | `test_sparse_stereo` | full pipeline, SAD window 15 (no-overflow path) |
| `edge` | `test_edge` | negative-drange edge case (`FLT_MAX`) |
| `sad31` `sad31_sub` `sad17` `sad17_sub` | `test_sad31` | u16-overflow flush path (windows 31 and 17), base + subpixel |
| `flush_repro` | `test_flush_repro` | end-to-end regression for the flush/final-copy bug (expects disparity -20) |

The independent scalar reference in `tests/MatchingOracle.h` and
`tests/sad31_oracle.cpp` covers the approved milestone D semantics, including
the stereo and SAD-window fixtures. Run `sh tests/check_corrected_goldens.sh
build_dir out/handoff-0004/oracle-seq` to generate independent expected
outputs and compare the matching library binaries. This script writes only
to the ignored output directory; it never changes committed expectations.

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

## SIMD baseline and safety tests

`simd_baseline` (also registered with CTest) verifies exact SAD outputs against an independent scalar oracle and checks full-precision subpixel selection, the legacy scratch format, row boundaries, strided images and corrected matcher/Sobel semantics. A single fresh process can measure an available backend on a fixed 640x480/1000-point workload:

```sh
./build_seq/simd_baseline
./build_seq/simd_baseline --bench sad avx512 15 48 20
./build_seq/simd_baseline --bench subpixel avx2 32 128 20
./build_seq/simd_baseline --bench sobel sse2 15 128 20
./build_seq/simd_baseline --bench matcher-sub avx512 15 128 20
```

The arguments are operation, backend, window, disparity range and passes. SAD uses the exact candidate range; matcher ranges are capped at that value (all generated keypoints have sufficient left margin). Sobel ignores window/range; subpixel ignores range except for workload placement. Alternate at least three fresh runs of each compared backend and report median and spread; a single timing is not proof of improvement. Unavailable backends exit with code 77 rather than reporting fallback timings under the requested name. Low-level ISA-specific functions require a successful corresponding `cpuHas*()` check before direct calls when compiled for that ISA; normal matcher dispatch handles detection. For invalid shifted subpixel footprints refinement is skipped, retaining integer disparity. This safety behavior can change legacy border outputs. Subpixel selection uses full 32-bit costs; only the public scratch representation retains the low 16 bits. Use `matcher-pre` or `matcher-sub-pre` for pipeline timings with corrected prefiltering. Matcher benchmark output includes independently computed reverse-check counts outside timing.

### AVX-512 SAD optimization candidates

Configure with `-DSSBM_AVX512_SAD_VARIANT=LEGACY|TAILS|FULL` in separate build directories (default `FULL`, selected from the workstation comparison in `.ai/reports/report-0002.md`). `LEGACY` retains the existing 64-wide and byte-wise disparity tail kernels; `TAILS` changes only 16/32/48 disparity remainder processing; `FULL` additionally uses register-resident 16-bit horizontal remainder accumulation and simplified widening for 64 disparities. All share the existing logical-row boundary guard. The benchmark prints the compiled variant ID. Compare identical commands and fresh alternating processes, including full-tile, tail-heavy and multi-chunk windows.

### Exact-disparity partials and wide tile tuning

`SSBM_SAD_SLIDING_AVX2` and `SSBM_SAD_SLIDING_AVX512` are independent ON/OFF controls (defaults OFF and ON respectively). AVX2 uses MPSADBW for the common eight-candidate tail with exact 11-byte reads at edges; other partials retain the SSE2 remainder. AVX512 uses VDBPSADBW with masked exact-width loads/stores for 1..15 remaining candidates. Both keep the existing 16-bit chunk bounds. `SSBM_SAD_WIDE512` (default ON) processes 128 candidates together under FULL, sharing feature broadcasts across two 64-candidate groups. All controls preserve corrected milestone D outputs. The workstation comparison and AVX2 arbitrary-tail tradeoff are in `.ai/reports/report-0005.md`.

For comparisons across ranges, append a common placement range to `simd_baseline --bench ...` (e.g. `--bench sad avx512 15 120 100 128` and `--bench sad avx512 15 128 100 128`). This holds keypoint coordinates fixed across the range comparison; compare each candidate to the same-range control to isolate its effect. Without the optional argument, historical workload placement is unchanged.

### Further AVX2 partial and AVX512 window tuning

`SSBM_SAD_EXACT_AVX2` (default ON) supersedes the eight-only sliding option when enabled. Counts 1..7 use fixed-length safe loads and stores, counts 9..15 use overlapping groups of eight (overlap results are identical). No extra readable bytes are assumed. `SSBM_SAD_FIXED512` (default OFF) specializes windows 15,17,21,31 in 16/32/64/128-wide SAD tiles, retaining generic implementations for other windows. Both preserve the full corrected matching contract; the earlier AVX512 sliding and wide-tile options remain ON. Defaults follow the workstation comparison in `.ai/reports/report-0006.md`.

### Internally filtered SAD candidate

`SSBM_FILTERED_SAD_AVX2` and `SSBM_FILTERED_SAD_AVX512` (both OFF by default; see the workstation comparison in `.ai/reports/report-0007.md`) use single-window 16-bit accumulation for internally generated Sobel images with ftzero=31 and odd SAD windows 17..31. Pixel values are 0..62, so 31*31*62=59582. The selected AVX512 FULL generic and 128-wide tiles retain their logical-row margin guards. AVX2 uses its existing full-tile routines with a larger row chunk. Arbitrary partials and edge fallbacks stay on the proven general kernels; AVX512 legacy or fixed-window controls retain their raw path. Raw public kernels and direct matcher entry points are never granted the range bound. Windows <=15 already fit raw u16 accumulation; windows >31 use generic widening. The internal matcher passes the kernel pair by value to sequential/TBB range processing, no global/thread-local range state. No matching semantics change.

`simd_baseline --bench sad-pre avx512 31 128 100 128` times SAD on precomputed actual Sobel output; `matcher-pre` and `matcher-sub-pre` time the complete pipeline including prefilter. Compare equal-range, equal-window control/candidate runs. The benchmark reports the selected bounded entry (not per-call fallback counts); the standalone Linux guard harness is `tests/sad_bounded_guard.cpp`.

### Matcher pipeline tuning

`SSBM_MATCHER_SCRATCH` (default OFF) uses task-local stack SAD storage through 256 disparities and a heap fallback above 256, removes the unused legacy SAD scratch allocation and redundant matcher clears (scalar SAD still initializes itself), and places the 56-word subpixel scratch on the stack. `SSBM_REVERSE_MINIMUM` (default ON; see `.ai/reports/report-0008.md`) replaces reverse two-minimum tracking with an equivalent strict minimum reduction: the last candidate wins exactly when its cost is strictly smaller than all earlier candidates. Flat and singleton curves remain invalid; tied earlier minima still reject the match.

The high-level AVX2/AVX512 direct matcher wrappers now execute capability checks in the baseline translation unit before dispatching to ISA-specific kernels, sharing the same range loop. Low-level direct ISA kernels retain their capability preconditions. No public signatures or class layouts change.

For TBB benchmark builds, set `SSBM_BENCH_THREADS=1` (or 2, 4, 8) to cap TBB parallelism using global_control. The printed value is the concurrency limit, not an observed worker count. Existing default workload and timing remain unchanged when the variable is absent.

### Optional software-timer diagnostics

For stage attribution without privileged hardware counters, configure a separate sequential Release build with `-DSSBM_MATCHER_PROFILE=ON -DUSE_TBB=OFF` and run `SSBM_BENCH_PROFILE=1 ./simd_baseline --bench matcher-sub-pre avx512 15 120 50 128`. This diagnostic replays the same selected kernels and shared range loop, checks both the independent oracle and the public matcher, and reports prefilter, forward SAD/minima, reverse SAD/minimum and subpixel stage time and invocation counts. Warmups are excluded. Unassigned wall time includes scratch, clearing, geometry, dispatch, output processing and observer overhead. Empty-scope calibration is only a diagnostic; the short per-keypoint timers perturb execution, so compare against a normal uninstrumented build and do not treat stage times as exact production percentages. No TBB stage attribution, no privileged settings, no timing-based default selection using the diagnostic build. Default OFF compiles out timers and retains the original internal signature.

### Subpixel and Sobel candidates

The subpixel register path accumulates seven costs independently, reduces only at the end, and writes the legacy modulo-65536 scratch format. Exact-width loads are used for 8/16/24/32-column windows. The AVX512 PAIR variant combines two rows in one ZMM register for widths 24/32. All current variants select using full-precision costs; legacy wide paths are replaced by the register implementation. Both Sobel packing variants use the corrected fourth-row gradient and preserve scalar tail coverage.

Compile-time controls (independent, no hot-loop variant dispatch):
- `SSBM_SUBPIXEL_SSE2_REGISTER` and `SSBM_SUBPIXEL_AVX2_REGISTER`: ON (default) / OFF (legacy narrow windows only).
- `SSBM_SUBPIXEL_AVX512_VARIANT`: PAIR (default, ZMM) / REGISTER (YMM) / LEGACY (narrow windows only; wide windows use REGISTER).
- `SSBM_SOBEL_AVX2_PACK` and `SSBM_SOBEL_AVX512_NARROW`: ON (default) / OFF (legacy).

Defaults were selected using the workstation comparison in `.ai/reports/report-0003.md`.

`simd_baseline` prints the settings; compare fresh alternating processes with identical options except the candidate under test. Sobel reports a whole-image hash after timing rather than the previous single-pixel checksum. New and legacy timings should be compared at the same revision.

## Benchmarks (SSE vs AVX2)

Results are reported in [`benchmarks/report.md`](benchmarks/report.md)
(sequential vs parallel matcher, and SSE vs AVX2 `computeSADvector` over
1000 random keypoints, 640x480, ndisp 64..240); raw outputs live in
`benchmarks/raw/`.

```sh
./tests/run_bench.sh     # builds all four configs, runs the full suite, re-runs ctest
```

It builds and compares four library configurations:

| build | TBB | AVX2 |
|---|---|---|
| `build_seq` | no | yes (runtime dispatch) |
| `build_seq_sse` | no | no (`-DUSE_AVX2=OFF`, SSE-only control) |
| `build_tbb` | yes | yes |
| `build_tbb_sse` | yes | no |

Two bench executables (built into every config):

- `bench_kernels` — A/Bs `computeSADvector`, `computeSubpixelDisparity` and
  `prefilterXSobel` (SSE vs AVX2 variants, medians over 9 rounds x 2000 iters,
  with a bit-exactness check). Only meaningful in the AVX2 builds.
- `bench_pipeline [sub] [pre] [iters=100] [W=320 H=240]` — full
  `operator()` on the scaled synthetic pair (271 points at 320x240, up to
  ~4700 at 1280x960). Compare the same mode across the four builds.
- `bench_sad [iters=20] [sadws=15] [npts=1000] [W=640 H=480] [seed]` —
  SAD-vector cost (subpixel off, prefilter off) over 1000 random keypoints
  on a 640x480 synthetic pair, sweeping `nDisparities` over
  `{64, 80, 96, ..., 240}` (64 + 16*k). Run the same binary in the
  sequential (`build_seq`) and parallel (`build_tbb`) builds to compare the
  sequential vs parallel variant; the printed checksums must be identical
  across builds.
- `bench_sad_kernels [iters=20] [sadws=15] [npts=1000] [W=640 H=480]` —
  direct A/B of `computeSADvector` (SSE) vs `computeSADvector_AVX2` (AVX2),
  computing the SAD vector for all 1000 keypoints per run, over the same
  `nDisparities` sweep. Only meaningful in AVX2 builds (unavailable AVX2 exits with code 77); verifies the outputs
  are bit-exact.

Typical results (medians, this machine: AVX2 CPU, Release):
subpixel kernel **~1.48x** at `ipl_ws=32`, SAD kernel 1.0-1.7x (gains scale
with disparity range: ~1.0x at `drange=32` up to ~1.7x at `drange=240`),
prefilter **~1.42x**; end-to-end `bench_pipeline` ~0.23 ms sequential vs
~0.04 ms with TBB on the 320x240/271-point scene (~6x from parallelism;
AVX2's share is larger at bigger disparity ranges / image sizes).

## Visualization tool (ssbm_visualize)

`src/ssbm_visualize.cpp` is a self-contained demo of the whole pipeline:

1. loads an image and creates the **right stereo view** by horizontally
   shifting it with `cv::warpAffine` (bilinear, so **any sub-pixel shift**
   works, e.g. 8.25 px — content moves left, as for a right camera, and the
   exposed right edge becomes a black band);
2. applies the **Sobel filter** — `cv::Sobel` magnitude (saved to
   `ssbm_sobel.png`) plus the SSBM X-prefilter `prefilterXSobel` (threshold
   31) when prefilter mode is on;
3. detects **Harris corners** (`cv::cornerHarris`, k=0.04, 10% of max);
4. computes disparities with the **sample-correlation (SAD) matcher**, both
   through the public `sampleCorrelationSAD` / `sampleCorrelationSAD_AVX512`
   entry points and with each kernel forced (sequential / SSE / AVX2 /
   AVX-512), then **compares the four implementations** (time, valid count,
   max absolute disparity difference vs the sequential reference — they are
   bit-exact);
5. draws the **stereo pair as one image** (left = input, right = shifted view)
   with a green match line from every left keypoint to its SSBM match in the
   right view (red keypoint circle, cyan match circle, red X on failed
   consistency checks) plus a legend and the results table, saved to
   `ssbm_visualization.png`.

```sh
./build_seq/ssbm_visualize                 # defaults: sample.jpg 8.25 ...
./build_seq/ssbm_visualize sample.jpg 8.25 out.png
./build_seq/ssbm_visualize sample.jpg 8.00 out.png        # integer shift
./build_seq/ssbm_visualize my.jpg 12.50 out.png 0 0       # subpixel off, prefilter off
./build_seq/ssbm_visualize my.jpg 12.50 out.png 0 1 48 15 1   # nDisparities 48, sadws 15, show window
```

Arguments: `[image] [shift] [out] [subpixel] [prefilter] [nDisparities] [sadws] [show]`
(defaults: `sample.jpg 8.25 ssbm_visualization.png 1 1 32 15 0`). The shift is
in pixels and may be fractional (0.25/0.5/0.75 px steps). On the shipped
`sample.jpg` (512x512) with an 8.25 px shift, all 394 Harris keypoints match
validly, all four SIMD variants agree bit-exact, and the mean disparity is
~8 px as expected.

## Known pre-existing issues (behavior preserved on purpose)

- **Prefilter ignored in the sequential build.** In `operator()`, the
  `#ifdef HAVE_TBB` branch passes the prefiltered images to
  `sampleCorrelationSAD`, but the `#else` branch passes the raw images, so
  the `prefilter` flag has no effect without TBB. Fixing it changes the
  sequential subpixel+prefilter results and would break the reference outputs,
  so it is left as a deliberate, separate change.
- The unused `SampleCorrelationMutex` static member is kept (harmless).

## Provenance

Derived from `Sparse_stereo_BM_CMake_improved/` (library sources) and the
verification harness from `ssbm/harness/` (test sources + reference outputs).
The original algorithm (pre-memory-improvements) is kept for reference in
`ssbm/orig_fixed/`.
