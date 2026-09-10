# TODO — recommended fixes (from SIMD analysis)

Analysis performed on this machine (AMD Ryzen 9 9950X, Zen 5, AVX2 + AVX-512F/BW/VL,
GCC 13.3, OpenCV 4, TBB oneAPI). Verification artifacts live in `/tmp/ssbm_tests/`
(probes 6–9, `bench_pre.cpp`, `pre_orig.cpp`/`pre_new.cpp`, restored `tests/`,
`libssbm.a`). **Copy the probes you want to keep into `tests/` before `/tmp` is
wiped** — probe8/probe9 are ready-made regression scenarios for item 1.

Priorities: P0 = broken build / correctness, P1 = verified perf + test coverage,
P2 = optional performance work, P3 = housekeeping.

---

## P0-1. Fix SAD flush/final-copy data-loss bug (SSE + AVX2)

**Status: DONE.** Applied the exact `else { sad32[i] += sad16[i]; }` fix to the
SSE kernel (`src/SparseStereoBM.cpp`) and the AVX2 kernel
(`src/SparseStereoBM_AVX2.cpp`). (No AVX512 file remains — see P0-2b, Option A.)
Verification: `test_sad31` (SADWS 31/17, base+subpixel, 271 keypoints) matches
the independent scalar full-window oracle `tests/sad31_oracle.cpp` bit-for-bit;
`test_flush_repro` (probe8/probe9 scenarios) returns the full-window argmin
(disparity -20) in both scenarios; all 5 original SADWS=15 reference tests
pass with unchanged expected outputs.

**What:** when `overflow_possible && coppied_sad16`, the residual `sad16`
(rows accumulated after the last flush) is silently dropped — the final `sad32[i]
= sad16[i]` copy is skipped. With the default `SADWindowSize=31`, flushes happen
after rows 8/16/24 of 31 and the last 7 rows (mrow+9…mrow+15) never contribute.
Triggers for any `SADWindowSize ≥ 17` (`sad_ws²·255 > 65535`). Proven:
kernel output == SAD of first 24 rows only (probe6/7); end-to-end demos: true
disparity 20 → shipped code returns 5 (probe9) or "no match" (probe8).

**Where (identical logic in all three):**
- `src/SparseStereoBM.cpp:286` (SSE; flush block 271–283)
- `src/SparseStereoBM_AVX2.cpp:185` (AVX2; flush block 170–183)
- `src/SparseStereoBM_AVX512.cpp:73` and `:123` (if the AVX512 file is kept, see P0-2)

**Change (same shape in every kernel):**

```cpp
// before:
if(!overflow_possible || (overflow_possible && !coppied_sad16))
{
    for(int i=0; i<drange; i++) sad32[i] = static_cast<unsigned int>(sad16[i]);
}

// after:
if(!overflow_possible || !coppied_sad16)
{
    for(int i=0; i<drange; i++) sad32[i] = static_cast<unsigned int>(sad16[i]);
}
else
{
    for(int i=0; i<drange; i++) sad32[i] += static_cast<unsigned int>(sad16[i]);
}
```

**Verification:**
1. `probe6`/`probe7`: kernel output must now equal the scalar full-31-row SAD
   (`sse == true(31r) : 1`).
2. `probe9`: end-to-end disparity must be 20 (not 5); `probe8`: must be 20
   (not −112/"no match").
3. All 5 existing reference tests must still pass **unchanged** (they use
   `SADWS=15`, which never enters the overflow path — outputs must not move).

**Risk:** output changes for every real-world run with `SADWindowSize ≥ 17`
(the fix is the whole point). Existing committed expected outputs (all
`sad_ws=15`) are unaffected, but any external consumers of `SADWindowSize≥17`
results will see corrected disparities. Document in README changelog.

---

## P0-2. Make the project build (CMake + AVX512 TU)

**Status: DONE (Option A).** Dangling `benchmark.cpp` target removed (bench
executables `bench_kernels`/`bench_pipeline` live in `tests/` and are built by
CMake). `src/SparseStereoBM_AVX512.cpp` deleted (`git rm`), its three header
declarations removed, no `-mavx512f` anywhere. `CMakeLists.txt` rewritten:
`USE_TBB` (OFF default) / `USE_AVX2` (ON default) / `BUILD_TESTING` options,
`HAVE_TBB` public definition, TBB linked when found (REQUIRED with
`USE_TBB=ON`), `-mavx2` applied per-TU to the AVX2 file only (MSVC
`/arch:AVX2`), 10 ctest entries via `tests/compare.sh`. Build succeeds;
`nm -C` shows exactly one `cpuHasAVX2` definition, zero AVX512 symbols;
`objdump` confirms the AVX2 kernels (incl. the P1-1 `VPMOVUSWB` prefilter)
in the `.so`. All 10 tests pass in the `build_seq`, `build_tbb` and
`USE_AVX2=OFF` (SSE-only) builds — the SSE-only build is bit-identical to the
AVX2 dispatch on non-AVX2 hardware by construction (runtime CPUID).

Working tree currently fails at CMake configure, then would fail to compile and
link even after that.

### P0-2a. `CMakeLists.txt` — remove dangling target
- **Line 31:** `add_executable(benchmark benchmark.cpp)` → `benchmark.cpp` does
  not exist → CMake configure error. Delete lines 30–36 (target + its
  `target_link_libraries`/`target_compile_options`), or restore the file from
  the benchmark suite (`/tmp/ssbm_tests/bench_kernels.cpp` is the surviving
  kernel bench; commit it under `tests/` if you want a bench target).

### P0-2b. `src/SparseStereoBM_AVX512.cpp` — repair or delete
Currently: new/untracked, in `LIB_SOURCES` (CMakeLists:18), never dispatched,
and it breaks build, link, and (if it ran) correctness.

**Option A (recommended for now): delete.**
- Remove line 18 from `LIB_SOURCES`; drop `-mavx512f` from line 27 (keep
  `-mavx2`, ideally as a per-TU flag on the AVX2 file only — see P3-2).
- Remove the three `static ... _AVX512` declarations from
  `include/SparseStereoBM.h` (lines 67–69).
- `git rm` / delete `src/SparseStereoBM_AVX512.cpp`.
- Zero output impact: none of these symbols are ever called (no
  `cpuHasAVX512()` exists, no dispatch site).

**Option B (if you want to keep a path toward AVX-512): fix the file.**
All of the following are required:
1. Add `#include <cpuid.h>` (GCC `__cpuid`; line 16 et seq).
2. Line 60: `_mm256_extractsi128` is MSVC-only → use `_mm256_extracti128`
   (or restructure — see point 4, the whole function should go anyway).
3. Line 56: `_mm256_cvtepu8_epi16(df)` takes `__m128i` — passing `__m256i` is a
   type error **and** semantically wrong: only low 16 bytes convert, so per
   32-disparity chunk only `diff[0..7]` reaches the accumulator (slots
   d+8…d+15 get 0, d+16…d+31 get 0) — 3/4 of each chunk lost.
4. Delete the in-TU `computeSADvector_AVX2` (lines 36–85) entirely — it
   duplicates the working definition in `SparseStereoBM_AVX2.cpp` (multiple
   definition at link) and is the broken function in point 3.
5. Delete the empty stubs `computeSubpixelDisparity_AVX2` (76–80, no-op — no
   memset, no compute, `dispval` untouched) and `prefilterXSobel_AVX2`
   (81–84, leaves `dst` uninitialized) — duplicate symbols again.
6. `computeSADvector_AVX512` (87–125): main loop is semantically OK
   (`_mm512_cvtepu8_epi16(__m256i)` converts all 32 bytes → 32 u16 lanes), but:
   - add the P0-1 flush fix at line 123;
   - 512-bit `sad16` load/store is fine (unaligned `loadu`/`storeu`);
   - requires **AVX512BW** (`PMOVZXBW zmm`) — CMake must pass `-mavx512bw`
     (or guard the TU and only compile it when the target supports it).
7. Add `bool cpuHasAVX512()` (CPUID leaf 7 EBX bit 16 = AVX512F, bit 30 =
   AVX512BW, plus the same OSXSAVE/XGETBV dance as `cpuHasAVX2`), declare it in
   the header, and add dispatch sites in `sampleCorrelationSAD_SSE` /
   `sampleCorrelationSAD_SSEParallel` (the `_AVX2` call sites) with
   `cpuHasAVX512() ? ..._AVX512 : ..._AVX2`.
8. Wrap the TU in `#ifdef __AVX512F__` (with the no-AVX512 fallback delegating
   to the `_AVX2` functions, as the `#else` block of the AVX2 file does).
9. Verify bit-exactness against SSE with a `sad_ws=15` and `sad_ws=31`
   comparison harness before enabling dispatch.

### P0-2c. Verify build
```sh
cmake -S . -B build_seq && cmake --build build_seq -j
```
must succeed and produce `libSparseStereoBM.so` with no duplicate symbols
(`nm -C` check), then run the 5 reference tests.

---

## P1-1. Prefilter AVX2: replace `widen16` load dance (verified 0.89× → 1.29×)

**Status: DONE.** All six `widen16(...)` calls in `prefilterXSobel_AVX2`
replaced with single 128-bit load + `_mm256_cvtepu8_epi16`; `widen16` deleted
(`hi128` kept — still used by the SAD flush). Verified: `stereo_pre` /
`stereo_sub_pre` ctest entries pass against the unchanged reference outputs
(bit-identical to the old AVX2 and to SSE); `bench_kernels` prefilter now
~1.42× vs SSE (was 0.89×), 24 `VPMOVUSWB` instructions in the prefilter
symbol. README benchmark section updated.

**What:** `src/SparseStereoBM_AVX2.cpp:414–424` widens each 16-byte input with
`widen16(lo, hi)` = 2×`PUNPCKLBW` + `INSERTQ` per register (12 registers per
16-pixel block); `INSERTQ` costs extra µops/latency, making the "AVX2"
prefilter **slower than SSE** (0.89× measured).

**Change:** the two 128-bit halves are contiguous, so each becomes one 16-byte
load + one `_mm256_cvtepu8_epi16` (PUNPCKLVBW):

```cpp
// before (6 instances, lines 414–424):
__m256i c0 = widen16(_mm_loadu_si128((const __m128i*)(srow0 + x - 1)),
                     _mm_loadu_si128((const __m128i*)(srow0 + x + 7)));
// after:
__m256i c0 = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i*)(srow0 + x - 1)));
```
(same for c1, c2, d0, d1, d2; then delete the now-unused `widen16` helper at
line 71 — `hi128` at line 81 is still used by the pack phase).

**Verification (already done once, repeat after edit):**
- `bench_pre.cpp` pattern: random 640×480, `ftzero=31` → output must be
  **bit-identical** to SSE and to the old AVX2; timing must show ≥1.2× vs SSE
  (was 0.89×, patched 1.29×).
- Re-run the 5 reference tests (prefilter mode) — outputs must not change.

**Docs:** README "Benchmarks" says "prefilter ~1.0x" — update to the new
number after this fix.

---

## P1-2. Add regression coverage for the overflow/flush path

**Status: DONE.** `tests/test_sad31.cpp` (SADWS 31/17, optional subpixel,
same scene as `test.cpp`), `tests/sad31_oracle.cpp` (independent scalar
full-window reference — 32-bit SAD accumulation, exact replicas of
`findLocalMinima`, the LR check and the u16-wrapping subpixel slots;
cross-validated bit-exact against the committed SADWS=15 references), and
`tests/test_flush_repro.cpp` (probe8/probe9 ports with hard-coded expected
disparity -20). All wired into CTest with the `compare.sh` +
`tests/expected/<seq|tbb>_*.txt` convention (4 `sad*` entries + 1
`flush_repro`); the oracle-generated expected files carry a header comment
noting they derive from the scalar oracle, not the library.

**Gap:** every test uses `SADWS=15` (no overflow path), which is exactly why the
P0-1 bug shipped. `tests/test.cpp:8`, `tests/edge.cpp:7`,
`tests/bench_kernels.cpp:66`.

**Add:**
1. `tests/test_sad31.cpp`: same structure as `test.cpp` but `SADWS=31`
   (and a second run with `SADWS=17`), **expected outputs generated from an
   independent scalar full-window reference** (e.g. adapt probe6's scalar SAD +
   a scalar argmin/subpixel oracle) — *not* from the library output (that would
   re-encode the bug).
2. `tests/test_flush_repro.cpp`: port of probe8/probe9 (the "lost rows are the
   only cue" and "argmin flips" scenarios) with hard-coded expected disparities
   (20 in both). These fail on the unfixed code, pass after P0-1.
3. Wire both into CTest the same way as the existing 5 tests (see
   `tests/compare.sh` + `tests/expected/` convention); add their expected files
   to `tests/expected/`.
4. Note in `tests/README` (or test header) that expected outputs for
   `SADWS≥17` derive from the scalar oracle.

**Also restore** `tests/` to the working tree (currently deleted in the working
tree, present in git HEAD — `git checkout -- tests` or copy from
`/tmp/ssbm_tests/`).

---

## P2-1. (Optional) SAD kernel: register-accumulator restructure (~1.5–2× headroom)

Current AVX2 SAD (`SparseStereoBM_AVX2.cpp:100`) does 4×(128-bit load+add+store)
on `sad16` per (row, col, 32-disp chunk) — accumulator rmem traffic is ~2/3 of
the instruction mix.

**Plan:**
1. Invert loop order: disparity-chunk outer (`d` in steps of 32), rows `m`
   inner, cols `n` innermost.
2. Keep the accumulator for the chunk in 2×256-bit u16 register vectors
   (lo/hi 16 slots) instead of memory.
3. Flush every 8 rows: `sad32[d..d+31] += (u32)reg` (8·31·255 = 63,240 < 65,536,
   so u16 per-slot values cannot overflow within a batch; u16 addition is
   associative mod 2¹⁶, so results stay bit-identical to the per-column SSE
   order — and, after P0-1, to the correct full-window sum).
4. Keep the 16-wide scalar/vector tail for `d = drange & ~31` as is.
5. Verify bit-exactness vs SSE for `sad_ws ∈ {9,15,17,31}` and several
   `drange` values (extend the `bench_kernels` comparison harness), then
   benchmark.

**Expected:** removes almost all accumulator load/store traffic; projected
1.5–2× over current AVX2 (1.30× → ~2× vs SSE at drange=240).

---

## P2-2. (Optional) Subpixel kernel: vectorized slot reduction (~1.3× headroom)

Current AVX2 subpixel wide path (`SparseStereoBM_AVX2.cpp:212`, `add_slot` at
~line 224) does, per slot per row: scalar extract of the reduced SADPD sum +
u16 slot load/add/store → ~21 rmem ops + 7 `VEXPEXTRD` per row.

**Plan:**
1. Keep the 7 slot sums in u16 lanes of two 128-bit register accumulators
   (slots 0–3, 4–7; 7 u16 = 112 bits).
2. Reduce each `SADPD` result vector-ly: `add_epi32(lo,hi)` → `hadd_epi32`
   → `cvtepi32_epi16` (sum in one u16 lane, rest zero) — no scalar extract.
3. `add_epi16` into the register accumulators; store the two accumulators to
   `sad16` **once** at the end (u16 wrap matches SSE per-row wrapping: max
   per-row per-slot = 32·255 = 8160 < 65536).
4. Leave the `ipl_ws ≤ 16` narrow path as-is.
5. Verify bit-exactness vs SSE for `ipl_ws ∈ {16,24,32}` (extend the
   `bench_kernels` harness), then benchmark.

**Expected:** ~47 vector ops/row vs ~82 today, zero rmem in the loop; projected
1.49× → ~1.9× vs SSE at `ipl_ws=32`.

---

## P3-1. Sync CMake options / README with reality

**Status: DONE** (with the deliberately-kept prefilter quirk re-confirmed). CMake
options and `HAVE_TBB` restored (see P0-2); README Layout/Build/Tests/
Benchmarks sections updated to match the tree (10 ctest entries, new test
files, measured benchmark numbers); README intro now documents the P0-1 SAD
flush fix and its `SADWindowSize≥17` output change. The "prefilter ignored in
the sequential build" quirk was re-evaluated and left as-is (behavior
preserved, documented in source and README; `seq_pre`/`seq_sub_pre`
reference files confirm the documented no-op).

- CMake dropped `USE_TBB` / `USE_AVX2` and the `HAVE_TBB` definition, but
  `find_package(TBB REQUIRED)` (line 9) and all `#ifdef HAVE_TBB` code remain:
  the TBB parallel path is **dead code** in this tree and TBB is a hard
  dependency for nothing.
  - Either restore `-DHAVE_TBB=ON` via a `USE_TBB` option (header `#ifdef`
    blocks then compile: `ComputeSampleCorrelationParallelTBB`,
    `sampleCorrelationSAD_SSEParallel`), or make TBB optional and accept the
    sequential-only build (README currently documents both).
- README "Layout" lists `tests/` and `bench_kernels`/`bench_pipeline`;
  "Build" documents `USE_TBB=ON`; "Benchmarks" lists 4 build configs and
  `tests/run_bench.sh` — none of which match the current tree. Update README
  after P0/P1 land (including the prefilter number from P1-1).
- README "Known pre-existing issues": consider adding the P0-1 SAD flush bug
  *after* it is fixed (as a fixed bug), and re-evaluate the deliberately-kept
  "prefilter ignored in sequential build" issue
  (`SparseStereoBM.cpp:789`, `#else` branch passes raw `left`/`right`) — fixing
  it changes sequential sub+pre outputs and requires regenerating those
  expected files.

## P3-2. (Optional) Per-TU compile flags

**Status: DONE.** `-mavx2` is now a `set_source_files_properties` per-TU flag on
`src/SparseStereoBM_AVX2.cpp` only (MSVC: `/arch:AVX2`); nothing else in the
build requires the AVX2 target.

Move `-mavx2` from target-wide (`CMakeLists:27`) to a
`set_source_files_properties(src/SparseStereoBM_AVX2.cpp PROPERTIES
COMPILE_OPTIONS "-mavx2")` so the target no longer needs the flag globally
(matches the README's "no other part of the build requires the AVX2 target").
Only relevant if you also keep a future AVX-512 TU (then it gets
`-mavx512f -mavx512bw -mavx512vl` per-TU).

## P3-3. (Optional) Header cleanup

**Status: DONE.** `_subPixelDisparityWindowSize` member removed; `_AVX512`
declarations removed (file deleted); trailing whitespace in the header
removed. `sampleCorrelationSAD_SSEParallel` left as-is (reachable under
`HAVE_TBB`; TBB is no longer dead — `USE_TBB=ON` builds are tested).

---

## Final verification checklist (run after all P0/P1 items)

- [x] `cmake -S . -B build_seq && cmake --build build_seq -j` succeeds.
- [x] `nm -C libSparseStereoBM.so | grep -c cpuHasAVX2` → 1 (no duplicate symbols).
- [x] All 5 original reference tests pass with **unchanged** expected outputs
      (they use `SADWS=15`).
- [x] New `SADWS=17`/`SADWS=31` tests (P1-2) pass; probe8/probe9 scenarios
      return the full-window argmin (disparity −20 under the library's
      left−right sign convention; magnitude 20 as stated above).
- [x] `bench_kernels`: all `match=yes`; prefilter 1.42× vs SSE (was 0.89×).
- [ ] If P2 items done: bit-exactness harness passes for all tested
      `sad_ws`/`ipl_ws`; new speedups measured and README updated.  *(skipped —
      optional, not done)*
- [x] README "Benchmarks" and "Layout" match the tree; changelog notes the
      `SADWindowSize≥17` output change.
