# Report 0001 — Tier 2 integration baseline

**Status:** completed with limitations below. Branch `master`; input `531f750c0610d3bb21d72957960f6fc06ff52296`; tested source revision `99502e24bbbdf77da6e5eb5960b2331481ed25fa` (the subsequent report-only commit does not change source). This is known-good only for the checks and machine described here, not a portability certification. No golden files changed.

## Environment and build

Checkout: `~/workspace/ssbm`; no project archive location was actually specified in `.ai/PROJECT.md`, and none was identified. Temporary raw logs are under `/tmp/ssbm-*-0001.log` and `/tmp/ssbm-{config,build,ctest}-*.log` (ephemeral, not an established archive). Existing unrelated untracked `.env` was left untouched. Linux x86-64 Ubuntu 24.04, kernel 7.0.0-44-generic, AMD Ryzen 9 9950X, 16 cores/32 logical CPUs; GCC 13.3.0, CMake 3.28.3, OpenCV 4.6.0, TBB 2021.11.0. Available affinity 0-31; sequential timings pinned CPU 0, one application thread. No host settings changed.

Separate in-checkout builds: `build_handoff_seq` Release TBB OFF AVX2/AVX512 ON; `build_handoff_sse` Release TBB OFF AVX2/AVX512 OFF; `build_handoff_tbb` Release TBB ON AVX2/AVX512 ON; all built successfully. Configure using `cmake -S . -B build_handoff_seq -DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DUSE_TBB=OFF -DUSE_AVX2=ON -DUSE_AVX512=ON`, changing directory/options for the others. Release uses `-O3 -DNDEBUG`, C++17. `CpuFeatures.cpp` command contains no AVX target option; AVX2 and AVX512 source files use their corresponding per-source flags. Detector object disassembly contains no AVX vector instructions.

Initially all three builds failed: `tests/simd_baseline.cpp` benchmark SAD call omitted `i_feat`. Fixed call to specify `i_end=x, i_feat=x`; rebuilt all. The regression's independent oracle calls were already correct.

## Validation

- CTest: sequential 11/11, SSE-only 11/11, TBB 11/11 passed; zero failures/skips in each. No golden output differences detected.
- Debug ASan+UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`, both ISAs ON, TBB OFF): `simd_baseline|edge|sad31|sad17|flush_repro` 7/7 passed, zero failures/skips. Command: `ctest --test-dir build_handoff_asan --output-on-failure -R 'simd_baseline|edge|sad31|sad17|flush_repro'`.
- Regression explicitly printed and exercised scalar, SSE2, AVX2 and AVX512 on the enabled build; SSE-only printed scalar and SSE2. SAD independent oracle: windows 1, 3, 7, 15, 17, 31, 33, 257 (257 only range 16); ranges 16, 32, 48, 64, 80, 112, 128 for others; random, worst-case and equal images, contiguous and strided ROI, final row/right edge. Subpixel independent legacy-cost oracle widths 8/16/24/32, interior and strided, plus invalid shifted footprint retaining disparity. Invalid matcher keypoints and invalid window checked. ASan does not prove absence of logical ROI overreads inside an allocated parent; no guard-page/poisoned-padding test was added.
- Detector: native reports SSE2, AVX2, AVX512; forcing each env switch 0 or 1 produced the corresponding enabled-build choices. With both compiled OFF, all four force combinations reported neither AVX backend. Matcher benchmarks verified selected backend before execution; matching checksums/counts across backends. Low-level ISA direct calls require capability checks. Current GCC Release disassembly for both high-level ISA-specific direct entry prologues uses baseline instructions before calling the detector; because those functions live in ISA-targeted translation units, other compilers/build options may emit unsupported instructions before their in-function checks. Baseline wrappers would be needed for a portable guarantee and are outside this tier.
- Object inspection found `vpmpsadbw` in AVX2 and `vdbpsadbw` in AVX512. No systematic hot-loop spill analysis was completed. Boundary fallback frequency was not instrumented: AVX2/512 SAD falls back to SSE near the logical right edge, and AVX2 also for window 3; AVX512 range tails use 16-wide work, so labels describe selected entry, not a guarantee every instruction is AVX512.

## Representative timings

Sequential Release, `taskset -c 0 ./build_handoff_seq/simd_baseline --bench OP BACKEND WINDOW RANGE 10`. Fixed 640x480/1000-point seed 987654321; each variant was a fresh process, in repeated SSE2, AVX2, AVX512 order, three rounds. Units ms/pass, median [min,max]. Checksums below are for 10 timed passes, identical across variants; valid count is matcher result count (0 for low-level operations). Warmup two passes. These are candidate-revision baselines, not comparisons with historical binaries.

| operation ws/range | SSE2 | AVX2 | AVX512 | checksum / valid |
|---|---:|---:|---:|---:|
| SAD 15/16 | .2155 [.2155,.2164] | .0590 [.0589,.0596] | .1209 [.1207,.1236] | 384035610 / 0 |
| SAD 15/32 | .3315 [.3236,.3346] | .0791 [.0717,.0792] | .2371 [.2077,.2372] | 383950930 / 0 |
| SAD 15/48 | .4147 [.4138,.4229] | .0988 [.0986,.0989] | .2663 [.2661,.2679] | 383103540 / 0 |
| SAD 15/64 | .5055 [.5045,.5073] | .1044 [.1038,.1045] | .0789 [.0777,.0806] | 383112460 / 0 |
| SAD 15/112 | .9141 [.9137,.9171] | .1957 [.1956,.1958] | .3392 [.3382,.3406] | 383649470 / 0 |
| SAD 15/128 | 1.0044 [1.0029,1.0050] | .2008 [.2004,.2019] | .1454 [.1450,.1460] | 383478700 / 0 |
| SAD 31/64 | 2.1363 [2.1356,2.1391] | .3714 [.3712,.3715] | .2008 [.1997,.2033] | 1638001290 / 0 |
| SAD 31/128 | 4.2506 [4.2501,4.2521] | .7453 [.7448,.7482] | .3789 [.3768,.3790] | 1636140240 / 0 |
| subpixel 32/128 | .1556 [.1556,.1560] | .1828 [.1827,.1843] | .1877 [.1870,.1903] | 382220190 / 0 |
| Sobel 15/128 | .0209 [.0208,.0223] | .0149 [.0149,.0149] | .0105 [.0105,.0109] | 0 / 0 |
| matcher 15/128 | 2.3870 [2.3792,2.3882] | .8903 [.8878,.8932] | .7760 [.7748,.7825] | 416510 / 607 |
| matcher-sub 15/128 | 2.4742 [2.4733,2.5298] | .9975 [.9943,1.3682] | .9000 [.8970,.9077] | 414800 / 607 |

Sobel checksum samples one pixel and happens to be zero, so it is a weak correctness witness; timing is not an independent full-image verification. Small timings, especially Sobel, are sensitive to noise; overlapping spreads are not evidence of a win. TBB timing with a controlled worker count, AVX2-only configuration, subpixel widths 8/24 timing, guard pages and legacy benchmark were omitted; no full sweep was run. Total test/benchmark execution was well below the 30-minute budget. Existing legacy subpixel wrapping, Sobel, uniqueness and sequential prefilter behavior are intentionally unchanged. No hardware stop signal observed; no privileged settings or GitHub Actions used.
