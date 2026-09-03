# Concept: Extending SparseStereoBM with AVX2 / AVX-512 SIMD Kernels

Status: proposal
Scope: `src/SparseStereoBM.cpp`, `include/SparseStereoBM.h`, `CMakeLists.txt`, `tests/`
Goal: add AVX2 and AVX-512 implementations of the SIMD hot loops, keep the current
SSE2 code as a first-class backend, and select the fastest available backend
**at runtime** per target machine.

---

## 1. Goals / non-goals

Goals
- G1: New kernels for the three SIMD hotspots (see §2) at 256-bit and 512-bit width.
- G2: The existing SSE2 code keeps working unchanged and remains selectable
      (fallback for old CPUs, reference for regression tests).
- G3: Runtime dispatch: at process start the library probes the CPU and picks the
      widest supported backend. No compile-time-only choice.
- G4: **Bit-exact identical output** across all backends for a given input.
      Existing `tests/expected/*.txt` outputs must continue to pass.
- G5: CMake auto-detects compiler support per backend; each backend compiles as
      its own translation unit with its own `-m` flags.

Non-goals
- No NEON/ARM, no GPU/omp-target offload, no algorithmic changes
  (SAD window logic, L-R consistency check, subpixel scheme stay as-is).
- No per-call backend switching; one backend per process run.

## 2. Current SIMD usage (what we extend)

All three functions are static members of `SparseStereoBM`; the hot one is
`computeSADvector`, called twice per keypoint (forward + consistency pass).

| Function | Current width | Loop structure | Notes |
|---|---|---|---|
| `computeSADvector` | SSE2, 16 px/iter | `for d += 16` over `drange` (always a multiple of 16, `dmax = (n>>4)<<4`) | epi8 abs via `adds_epu8/subs_epu8` pair; 16-bit accumulator in `sad16`, flush to 32-bit on overflow risk |
| `computeSubpixelDisparity` | SSE4.1, 16 px/iter | `for d += 16` over `ipl_ws` (8..32, **not** a multiple of 64) | `_mm_sad_epu8`; 3 accumulators per sub-offset |
| `prefilterXSobel` | SSE2, 8 px/iter | `for x += 8`, 2 output rows/iter | table-free SIMD path guarded by `CV_SSE2` |

`findLocalMinima` is scalar and not a bottleneck; left untouched.

Key invariants the new kernels rely on:
- `drange` is always a multiple of 16 (rounding of `dmax`). → clean 32-wide
  (AVX2) and mostly-64-wide (AVX-512) main loops, small tail.
- `ipl_ws` is a multiple of 8 in [8, 32] → AVX-512 subpixel kernel needs a tail.
- 16-bit accumulation + overflow flush logic is shared semantics; it must be
  reproduced **identically** in every backend (same number of flushes, same
  scalar flush loop) to keep outputs bit-exact.

## 3. Design principles

1. **Backend = function-pointer table, resolved once at init.**
   The hot loop bodies stay in the TBB/sequential drivers; only the three
   kernel call sites are indirected. The table is written once before
   `operator()` runs and read-only afterwards → safe under TBB
   `parallel_for` without atomics.
2. **One translation unit per backend, per-ISA compiler flags.**
   Intrinsics differ per ISA, so each backend lives in its own `.cpp` compiled
   with the matching flags. The SSE2 TU is the *existing* code moved verbatim
   (rename, no semantic edits) — that guarantees G4 for the reference backend.
3. **Aligned scratch buffers.**
   Current code uses `_mm_load_si128/_mm_store_si128` on `std::vector` scratch
   data, relying on de-facto 16-byte alignment of `malloc`. AVX2/AVX-512 need
   32/64-byte-aligned stores. Switch scratch buffers (`sad32`, `sad16_scratch`,
   `subpixel_scratch` in both drivers) to an `alignas(64)` allocation
   (`std::aligned_alloc` or a small aligned allocator). This is a safe cleanup
   for all backends; image reads stay `loadu` (cv::Mat rows are 16-aligned,
   not 64).
4. **Overflow semantics frozen.**
   The `(nloops+sad_ws)*255 > USHRT_MAX` flush decision and the scalar
   `sad32[i] += sad16[i]` flush are kept identical across backends. Each
   backend kernel is a straight width-port of the SSE2 kernel, so for a given
   input every backend performs the same scalar flushes.
5. **Dispatch order: env override > CMake forced > runtime detection.**
   - env: `SSBM_SIMD=sse2|avx2|avx512|auto` (default `auto`) — for testing and
     A/B runs.
   - CMake: `SSBM_FORCE_SIMD=auto|sse2|avx2|avx512` (default `auto`) bakes a
     compile-time default and can also prune build of backends the compiler
     cannot emit.
   - runtime: `__builtin_cpu_supports("avx2")` /
     `("avx512f") && ("avx512cd") && ("avx512bw") && ("avx512vl")` (GCC/Clang);
     `__cpuidex` on MSVC. Detection runs once in a static initializer / `init()`.

## 4. Architecture

### 4.1 New files

```
include/sparse_sbm/
  simd_dispatch.h        # Backend enum, Ops table, detection/selection API
src/simd/
  sad_sse2.cpp           # today's computeSADvector + computeSubpixelDisparity (moved verbatim)
  prefilter_sse2.cpp     # today's prefilterXSobel SIMD block (moved)
  sad_avx2.cpp
  prefilter_avx2.cpp
  sad_avx512.cpp
  prefilter_avx512.cpp
  dispatch.cpp           # cpu detection, env override, table population
src/SparseStereoBM.cpp   # drivers only; call ops->computeSADvector(...) etc.
tests/
  test.cpp               # + "--backend sse2|avx2|avx512" override flag
  bench.cpp              # new: timing per backend
```

### 4.2 Dispatch interface (`simd_dispatch.h`)

```cpp
namespace ssbm_simd {

enum class Backend { SSE2 = 0, AVX2 = 1, AVX512 = 2 };

// exact same signatures as the current static members
struct Ops {
  Backend backend;
  void (*computeSADvector)(const cv::Mat&, const cv::Mat&, int mrow,
                           int i_start, int i_end, int i_feat, int sad_ws,
                           unsigned int* sad32, unsigned short* sad16);
  void (*computeSubpixelDisparity)(const cv::Mat&, const cv::Mat&, int mrow,
                                   int i_feat, int ipl_ws, unsigned int sad_min,
                                   float& dispval, unsigned short* sad16);
  void (*prefilterXSobel)(const cv::Mat& src, cv::Mat& dst, int ftzero);
};

Backend detect();            // runtime CPU capability check
Backend current();           // selection: env > cmake-forced > detect()
const Ops& ops();            // resolved once, thread-safe (write-once init)

} // namespace ssbm_simd
```

Each backend TU defines its three free functions plus:
```cpp
const ssbm_simd::Ops ssbm_simd_ops_avx2 = { ssbm_simd::AVX2, f1, f2, f3 };
```
`dispatch.cpp` picks one table. The TBB driver and the sequential driver in
`SparseStereoBM.cpp` replace direct calls with `ssbm_simd::ops().computeSADvector(...)`.
`SparseStereoBM::init()` calls `ssbm_simd::ops()` first, so selection happens
before any `operator()`.

Why function-pointer table instead of virtual class / `switch`: the table
gives one indirect call (predictable), zero per-call branches, trivial
testability (any backend can be forced), and no vtable bloat in the hot path.

## 5. Kernel design per backend

### 5.1 `computeSADvector`

Common structure (all backends): same `drange` loop invariants, same overflow
flush, same final `sad16 -> sad32` copy. Only the inner `d`-loop changes width.

**SSE2 (existing, unchanged):** 16 elements/iter, `d += 16`.

**AVX2:** 32 elements/iter, `d += 32`, + one 16-wide (128-bit) tail. The
epi8 abs idiom is unchanged (adds_epu8/subs_epu8 pair — AVX2 has no native
8-bit abs). **Pitfall (per the Intel Intrinsics Guide, verified
empirically):** `_mm256_unpacklo/hi_epi8` operate *per 128-bit lane* ("low
half of each 128-bit lane") and do **not** yield a contiguous epi16
zero-extension. The accumulator is therefore updated per 16-byte chunk with
the exact 128-bit reference pattern (8 elements per unpack):
```cpp
inline void acc8(unsigned short* base, __m128i d, bool hi, __m128i z);
// acc8: acc += (hi ? _mm_unpackhi_epi8 : _mm_unpacklo_epi8)(d, z)   [8 slots]

for (int d = 0; d + 32 <= drange; d += 32) {
  __m256i v_ref = _mm256_loadu_si256((const __m256i*)(ptr_ref + n + d));
  __m256i diff  = _mm256_adds_epu8(_mm256_subs_epu8(v_ref, v_feat),
                                   _mm256_subs_epu8(v_feat, v_ref));
  acc8(sad16+d+0,  _mm256_castsi256_si128(diff),      false, z);
  acc8(sad16+d+8,  _mm256_castsi256_si128(diff),      true,  z);
  acc8(sad16+d+16, _mm256_extracti128_si256(diff, 1), false, z);
  acc8(sad16+d+24, _mm256_extracti128_si256(diff, 1), true,  z);
}
for (int d = drange-(drange%32); d < drange; d += 16) { /* 128-bit tail, unchanged */ }
```

**AVX-512F/CD/BW/VL:** 64 elements/iter, `d += 64` + 32-wide + 16-wide
tails (reusing the AVX2/SSE2 bodies; `drange % 64` ∈ {0,16,32,48}). The
512-bit width accelerates the diff computation (3 wide ops per 64 bytes;
note `_mm512_abs_epi8(_mm512_sub_epi8())` is **not** equivalent for byte
differences > 127, so the clamping idiom is kept). Accumulation again uses
`acc8` over 128-bit chunks extracted with `_mm512_extracti32x4_epi32`
(portable — `_mm512_extracti128_si512` is unavailable on GCC):
```cpp
for (int d = 0; d + 64 <= drange; d += 64) {
  __m512i v_ref = _mm512_loadu_si512(ptr_ref + n + d);
  __m512i diff  = _mm512_adds_epu8(_mm512_subs_epu8(v_ref, v_feat),
                                   _mm512_subs_epu8(v_feat, v_ref));
  acc8(sad16+d+0,  _mm512_castsi512_si128(diff),            false, z);
  acc8(sad16+d+8,  _mm512_castsi512_si128(diff),            true,  z);
  acc8(sad16+d+16, _mm512_extracti32x4_epi32(diff, 1),      false, z);
  acc8(sad16+d+24, _mm512_extracti32x4_epi32(diff, 1),      true,  z);
  acc8(sad16+d+32, _mm512_extracti32x4_epi32(diff, 2),      false, z);
  acc8(sad16+d+40, _mm512_extracti32x4_epi32(diff, 2),      true,  z);
  acc8(sad16+d+48, _mm512_extracti32x4_epi32(diff, 3),      false, z);
  acc8(sad16+d+56, _mm512_extracti32x4_epi32(diff, 3),      true,  z);
}
```

Expected gain: ~2× for the SAD loop on AVX2 (2× the epi8/epi16 throughput);
AVX-512 up to ~3–4× in isolation, in practice ~1.3–1.8× over AVX2 depending
on part (Skylake-X/SPR downclocking vs. Ice Lake/Arrow Lake).

### 5.2 `computeSubpixelDisparity`

**SSE2/SSE4.1 (existing):** 16 px/iter via `_mm_sad_epu8`; unchanged.

**AVX2:** 32 px/iter via `_mm256_sad_epu8`. Each 128-bit lane of the SAD
result holds 8 epi16 sums, so `v8 = lo128 + hi128` (epi16 add) gives
`v8[k] = chunk1_out[k] + chunk2_out[k]`. Subtlety: the reference kernel
accumulates with `unpacklo/hi_epi64`, which writes `out_k + out_{k+4}` into
positions 0..3 of each 128-bit accumulator and **never touches positions
4..7 (they stay zero)**. The AVX2 fold must reproduce that mapping exactly:
```cpp
__m256i s  = _mm256_sad_epu8(v_l, v_r);           /* 8 epi16 sums per 128-bit lane */
__m128i v8 = _mm_add_epi16(_mm256_castsi256_si128(s), _mm256_extracti128_si256(s, 1));
__m128i d  = _mm_add_epi16(_mm_unpacklo_epi64(v8, z), _mm_unpackhi_epi64(v8, z));
/* acc128 += d  (only positions 0..3 change; 4..7 stay zero, as in SSE2) */
```
`d += 32`, with 16-wide tail when `ipl_ws = 16|24` (always a multiple of 8;
simplest correct tail: fall back to the SSE `_mm_sad_epu8` body for the
remainder).

**AVX-512:** `_mm512_sad_epu8` gives 8 lanes × 4 sums per 64 bytes; same
permute/hadd fold to 8 contiguous epi16 sums. Since `ipl_ws ≤ 32 < 64`, the
AVX-512 path here is *mainly a tail*: simplest correct design is
“64-wide body only when `ipl_ws == 64` (never today) → otherwise use the
AVX2 kernel”. Conclusion: **the AVX-512 TU aliases the AVX2 kernel for
subpixel** — no separate 512-bit kernel; avoids a bug-prone path for a tiny
loop. (Documented as a deliberate choice, revisit if window sizes grow.)

### 5.3 `prefilterXSobel`

**SSE2 (existing):** 8 px/iter, 2 output rows per iter — unchanged, stays the
reference implementation.

**AVX2:** 16 px/iter: same 4-row `d = x+1 - x-1` structure with 128-bit
`loadu`/`unpacklo` widened to 256-bit (`_mm256_loadu_si256`,
`_mm256_unpacklo_epi8`), two `__m256i` rows of `d0..d3`, `v0/v1` epi16 combine,
`_mm256_packus_epi16` + `_mm256_min_epu8`, store 16 bytes per row. ~2×.

**AVX-512:** 32 px/iter, same pattern with `_mm512_*` intrinsics. Straightforward
port; kept as a separate kernel because this function runs on *whole images*,
not per keypoint.

(No AVX-VNNI/other ISA extensions needed — all ops are integer SAD/filter math.)

**Prefilter store pitfall (both wide backends):** 256/512-bit
`_mm256/_mm512_packus_epi16` pack **per 128-bit lane**: the row-packed
result is interleaved as `[v0[x..x+7], v1[x..x+7], v0[x+8..x+15],
v1[x+8..x+15], ...]` — **not** `[v0 row][v1 row]`. The two output rows must
be de-interleaved before storing (256-bit: `_mm256_permute4x64_epi64` with
imm 0x08/0x0D — note the 2-bit-per-destination immediate encoding;
512-bit: 64-byte stack round-trip + 8-byte `memcpy` per row). The
prefilter output is only observable in the TBB build (the sequential
branch computes but never uses it — see README), which is why
`tests/backend_equivalence.sh` covers the `pre` modes specifically.


## 6. Build system (CMake)

```cmake
# --- SIMD backend detection -----------------------------------------------
include(CheckCXXSourceCompiles)

check_cxx_source_compiles("
  #include <immintrin.h>
  int main(){ __m256i v=_mm256_setzero_si256(); return _mm256_testz_si256(v,v); }"
  SSBM_HAVE_AVX2)
check_cxx_source_compiles("
  #include <immintrin.h>
  int main(){ __m512i v=_mm512_setzero_si512(); return _mm512_testz_si512(v,v); }"
  SSBM_HAVE_AVX512)   # test only; flags below add -mavx512* on the TU

# SSE2 is assumed (already a hard requirement of the current code).
```

Per-TU flags:
```cmake
set_source_files_properties(src/simd/sad_avx2.cpp src/simd/prefilter_avx2.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx2")
set_source_files_properties(src/simd/sad_avx512.cpp src/simd/prefilter_avx512.cpp
  PROPERTIES COMPILE_OPTIONS "-mavx512f;-mavx512cd;-mavx512bw;-mavx512vl")
# MSVC: /arch:AVX2 and /arch:AVX512 as per-source options (CMake passes them
# through per file); requires VS 2017+ and recent Windows SDK for AVX-512.
```

Compiler-support fallbacks:
- If `!SSBM_HAVE_AVX512` (e.g., old MSVC/clang): the `avx512` backends are
  not compiled and `detect()` never returns `AVX512`; everything still works.
- `SSBM_FORCE_SIMD` (new option, default `auto`) can pin the backend at
  compile time (handy for CI on known hardware) and disables selection.
- The SSE2 backend is **always** compiled — it is the guaranteed fallback.

Runtime detection is independent of compile flags: a machine can be built on
an AVX-512 box and run on a 2015 CPU; it then dispatches to AVX2/SSE2.

## 7. Runtime selection

```
ops()  ←  SSBM_SIMD env var?  →  use it (validate against compiled-in backends,
           warn + fall back if unavailable)
       ←  else SSBM_FORCE_SIMD != auto?  → use it
       ←  else detect():  avx512f+cd+bw+vl ? AVX512
                          : avx2             ? AVX2
                          :                   SSE2
```
- Detection cost: a couple of `__builtin_cpu_supports` calls, once per process.
- Log the choice once (`std::cerr`, or a getter `ssbm_simd::current()` for
  diagnostics/tests).
- Container/VM caveat: on some hypervisors CPUID may advertise features the
  container cannot use; the env override exists precisely to step down in
  such cases. (Same class of caveat as OpenCV's own IPP dispatch.)

## 8. Testing strategy

Correctness (bit-exactness is the contract):
1. **Existing suite must pass on the dispatched backend.** All five ctest
   cases (base/sub/pre/sub_pre/edge, seq + tbb variants) compare against the
   existing `tests/expected/*.txt`. Since every kernel reproduces the SSE2
   arithmetic exactly, outputs stay identical — no expected files change.
2. **Cross-backend equivalence test (new):** extend `tests/compare.sh` /
   ctest to run the test binary with `SSBM_SIMD=sse2`, `=avx2`, `=avx512`
   (when available) and diff outputs pairwise against the SSE2 baseline in
   each run mode. Skips gracefully if the build lacks that backend.
3. **Boundary matrix:** add a debug-only assertion in `computeSADvector`
   drivers: `drange % 16 == 0`; unit-test kernel entry points with
   `drange ∈ {16, 32, 48, 64, 96, 112}` and `ipl_ws ∈ {8, 16, 24, 32}` so all
   tail combinations are exercised (the synthetic pair in `tests/test.cpp`
   with maxDisparity=120 already gives drange up to 112 = 64+32+16, which
   covers the AVX-512 tail; assert it in a comment).

Performance:
4. **`tests/bench.cpp` (new):** same synthetic pair as `test.cpp`, large
   keypoint count; time each forced backend (median of N runs), print a
   table. Not a pass/fail ctest — manual/CI-log artifact.
5. Optional ctest: bench with `add_test` marked `WILL_FAIL:false` only as a
   smoke run (1 iteration) to catch catastrophic regressions.

CI:
6. At least one job on generic x86-64 (no AVX) + one with AVX2/AVX-512 (e.g.,
   GitHub `amd64` runner supports both, plus a QEMU/CPU-flag matrix if
   vendor runners available).

## 9. Expected performance

| Kernel | SSE2 (today) | AVX2 | AVX-512 |
|---|---|---|---|
| `computeSADvector` (dominant, ~all per-keypoint time) | 1 | ~2× | ~1.4–2.5× vs AVX2 (part dependent; SKX throttling, ICL/SPR better) |
| `computeSubpixelDisparity` (small, 32×32 max) | 1 | ~2× | = AVX2 (aliased) |
| `prefilterXSobel` (whole image, once) | 1 | ~2× | ~2–3× |

End-to-end is dominated by `computeSADvector` (called twice per keypoint,
including the consistency path), so expect roughly **1.8–2.8× total matching
time** on AVX2 CPUs and up to **~3–4×** on modern AVX-512 parts with wide
disparity ranges. Note: with TBB enabled the kernels run on all cores, so
per-core SIMD gain multiplies directly into wall time.

## 10. Risks / open questions

| # | Risk | Mitigation |
|---|---|---|
| R1 | Bit-exactness broken by a width-port mistake (wrong tail, different flush timing) | SSE2 TU is the untouched reference + cross-backend diff test (§8.2); keep flush logic structurally identical per backend |
| R2 | Scratch-buffer alignment assumptions (current code already relies on 16B) | `alignas(64)` scratch allocation in phase 0, before any new kernel lands |
| R3 | AVX-512 downclock on older Xeons making it *slower* than AVX2 | optional: one-time micro-benchmark at init to rank AVX512 vs AVX2 (cheap SAD loop, ~µs); or document that `SSBM_SIMD=avx2` is the escape hatch. Default: trust CPUID, keep override |
| R4 | MSVC per-TU AVX-512 flag/SDK portability | compile-time feature gating (§6); AVX-512 TU simply not built on unsupported toolchains |
| R5 | Subpixel kernel already 16-bit-accumulates without overflow check (pre-existing) | preserve exact behavior; do **not** "fix" in this work (would change outputs); note in review |
| R6 | Indirect-call overhead of the dispatch table | one predictable branch per kernel call (per keypoint), negligible vs. the SAD loop |

Open question (decide before implementation): whether `detect()` should
include the R3 micro-benchmark by default or stay pure CPUID. Recommendation:
pure CPUID in v1, benchmark behind `SSBM_SIMD=auto-bench` later.

## 11. Implementation roadmap

- **Phase 0 — Refactor (no behavior change, all tests pass):**
  extract the three kernels + drivers into the file layout of §4.1; add the
  dispatch table with *only* the SSE2 backend registered; switch scratch
  buffers to 64B-aligned allocation. Result: identical outputs, identical
  performance, clean seams for phases 1–2.
- **Phase 1 — AVX2 backend:** `sad_avx2.cpp` (SADvector + subpixel) and
  `prefilter_avx2.cpp`, CMake detection, cross-backend equivalence test.
- **Phase 2 — AVX-512 backend:** `sad_avx512.cpp` (SADvector 64-wide + tail),
  `prefilter_avx512.cpp`; subpixel aliased to AVX2 (§5.2).
- **Phase 3 — Bench & polish:** `tests/bench.cpp`, README section on
  backends/`SSBM_SIMD`, CI matrix.

Each phase ends with the full ctest suite green on at least one non-AVX2
configuration (SSE2-forced), so the reference path is never regressed.
