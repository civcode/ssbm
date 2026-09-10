# Benchmark report: ssbm SAD-vector computation

Comparison of the **sequential vs parallel** variants of the sparse stereo
matcher and of the **SSE vs AVX2** `computeSADvector` kernels.

Raw outputs: [`raw/`](raw/) · Benchmarks: `tests/bench_sad.cpp`,
`tests/bench_sad_kernels.cpp` · Re-run everything with `tests/run_bench.sh`.

## Environment

| item | value |
|---|---|
| OS / kernel | Ubuntu 24.04, Linux 7.0.0-31-generic |
| CPU | AMD Ryzen 9 9950X, 16 cores / 32 threads, up to 5756 MHz (AVX2) |
| Compiler | GCC 13.3.0, C++17, `-DCMAKE_BUILD_TYPE=Release` |
| OpenCV | 4.6.0 |
| TBB | 2021.11 |

Build matrix: `build_seq` (USE_TBB=OFF), `build_tbb` (USE_TBB=ON),
`build_seq_sse` (USE_AVX2=OFF). All with AVX2 ON unless noted.

## Scenario (both benchmarks, identical)

- **Synthetic stereo pair, 640×480, 8-bit gray** — deterministic noise (LCG,
  seed 987654321) plus 40 randomly shifted blocks in the right image, so
  real disparity structure exists.
- **1000 random keypoints**, same seed, kept inside the SAD-window margin.
- `SADWindowSize = 15`, **subpixel off, prefilter off** — measured time is
  the SAD-vector work.
- `nDisparities` swept over **{64, 80, 96, 112, 128, 144, 160, 176, 192,
  208, 224, 240}** (64 + 16·k, k = 0..10).

## 1. Sequential vs parallel (`bench_sad`, `raw/bench_sad_{seq,tbb}.txt`)

Full `operator()` over all 1000 keypoints per run: forward SAD pass, local
minima, and the left-right consistency pass (a second SAD pass for points
with two close minima). Median over 20 timed runs after warmup.

The same binary is linked against the sequential build
(`sampleCorrelationSAD_SSE`) and the TBB build
(`sampleCorrelationSAD_SSEParallel` over `tbb::parallel_for`).

| ndisp | seq best | seq median | seq avg | tbb best | tbb median | tbb avg | speedup (median) | valid |
|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 64 | 0.908 | 0.925 | 0.927 | 0.099 | 0.113 | 0.118 | 8.2× | 829 |
| 80 | 1.065 | 1.067 | 1.068 | 0.099 | 0.110 | 0.110 | 9.7× | 829 |
| 96 | 1.194 | 1.198 | 1.200 | 0.101 | 0.110 | 0.111 | 10.9× | 826 |
| 112 | 1.318 | 1.324 | 1.326 | 0.103 | 0.109 | 0.111 | 12.1× | 824 |
| 128 | 1.448 | 1.451 | 1.454 | 0.108 | 0.111 | 0.112 | 13.1× | 821 |
| 144 | 1.561 | 1.576 | 1.595 | 0.115 | 0.118 | 0.118 | 13.4× | 823 |
| 160 | 1.667 | 1.672 | 1.674 | 0.126 | 0.130 | 0.137 | 12.2× | 823 |
| 176 | 1.767 | 1.777 | 1.777 | 0.134 | 0.139 | 0.144 | 12.3× | 821 |
| 192 | 1.883 | 1.887 | 1.890 | 0.129 | 0.138 | 0.140 | 13.5× | 822 |
| 208 | 2.002 | 2.006 | 2.008 | 0.126 | 0.132 | 0.133 | 15.1× | 821 |
| 224 | 2.093 | 2.098 | 2.101 | 0.131 | 0.135 | 0.137 | 15.3× | 821 |
| 240 | 2.165 | 2.174 | 2.174 | 0.137 | 0.141 | 0.143 | 15.4× | 821 |

(times in ms/run over all 1000 keypoints)

- The TBB build is **~8–15× faster** on the 32-thread machine; the advantage
  grows with the disparity range because the per-keypoint workload grows.
- **Correctness:** the per-keypoint checksums (valid count and disparity sum)
  printed by the benchmark are **bit-identical between the two variants for
  all 12 ndisp values** (verified by `diff`).
- The workload scales near-linearly with ndisp in both variants
  (seq 0.93 → 2.17 ms, tbb 0.11 → 0.14 ms from ndisp 64 to 240).

## 2. SSE vs AVX2 `computeSADvector` (`bench_sad_kernels`, `raw/bench_sad_kernels_avx2.txt`)

Direct A/B of the two kernels in one binary: for each ndisp, the SAD vector
is computed for **all 1000 keypoints** (forward pass only, same per-keypoint
parameters as the matching body, including the per-keypoint u32-buffer
zeroing). Median of 9 rounds × 20 such passes; the two outputs are compared
bit-exact for every keypoint.

| ndisp | SSE [ms] | AVX2 [ms] | speedup | bit-exact |
|---:|---:|---:|---:|:---:|
| 64 | 0.621 | 0.568 | 1.09× | yes |
| 80 | 0.762 | 0.648 | 1.18× | yes |
| 96 | 0.926 | 0.709 | 1.31× | yes |
| 112 | 1.030 | 0.784 | 1.31× | yes |
| 128 | 1.200 | 0.850 | 1.41× | yes |
| 144 | 1.279 | 0.903 | 1.42× | yes |
| 160 | 1.442 | 0.966 | 1.49× | yes |
| 176 | 1.560 | 1.019 | 1.53× | yes |
| 192 | 1.676 | 1.081 | 1.55× | yes |
| 208 | 1.786 | 1.136 | 1.57× | yes |
| 224 | 1.893 | 1.185 | 1.60× | yes |
| 240 | 1.998 | 1.227 | **1.63×** | yes |

(times in ms per full 1000-keypoint pass)

- **AVX2 is faster than SSE: 1.09× at ndisp=64 up to 1.63× at ndisp=240.**
  The gain grows with the disparity range because the SIMD-width advantage
  is in the per-column disparity loop; at small ranges per-keypoint
  overhead (buffer zeroing, window setup, row pointer handling) dominates.
- The kernels are **bit-exact** for every keypoint and every ndisp.
- Sanity check (`raw/bench_sad_kernels_sse_only.txt`): in the
  `USE_AVX2=OFF` build, `computeSADvector_AVX2` forwards to the SSE kernel,
  so both columns are identical (1.00×) — confirming the A/B above measures
  real AVX2 code (the header prints `avx2_build=1`).

## Conclusions

1. **Parallelization dominates:** the TBB variant beats the sequential one by
   ~8–15× on 32 threads at this problem size (1000 keypoints, 640×480), with
   bit-identical results.
2. **AVX2 helps the kernel but moderately:** 1.09–1.63× over SSE in
   `computeSADvector`, scaling with the disparity range; outputs are
   bit-identical to the SSE kernels.
3. Runtime kernel dispatch (`cpuHasAVX2()`) plus the TBB parallel body is
   therefore the fastest path: `build_tbb` at ndisp=240 finishes the 1000
   keypoints in ~0.14 ms (≈15× the sequential build, and the SAD portion
   itself another ~1.6× faster than SSE).

## Reproduction

```sh
cmake -S . -B build_seq     && cmake --build build_seq -j
cmake -S . -B build_tbb -DUSE_TBB=ON && cmake --build build_tbb -j
cmake -S . -B build_seq_sse -DCMAKE_BUILD_TYPE=Release -DUSE_AVX2=OFF \
    && cmake --build build_seq_sse -j

./build_seq/bench_sad 20        # section 1, sequential
./build_tbb/bench_sad 20        # section 1, parallel
./build_seq/bench_sad_kernels 20 # section 2 (AVX2 build)
./build_seq_sse/bench_sad_kernels 20 # section 2 sanity check (SSE-only build)
```

Or the full suite: `tests/run_bench.sh` (builds all four configs, runs the
kernel and pipeline A/Bs, and re-runs the 10 regression tests).
