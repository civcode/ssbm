# TODO — next session (ndisp=128 spike investigation)

Read `REPORT_128spike.md` first. Priority order below; P0 items resolve the core
open question (what sets the cycle-count regime). Build/run pattern and caveats are
in the report (§2, §3).

## P0 — identify the cycle-count regime mechanism

1. **Back-to-back layout vs regime correlation** (cheap, decisive for the ASLR/layout
   hypothesis).
   * Reuse `tmp_128q.cpp` structure: 15–20 blocks, median + f0.
   * Add at start: dump `/proc/self/maps` lines covering the two image pointers
     (pattern from `/tmp/pginfo.cpp`) and print `left.ptr`, `right.ptr`, kp-vector
     address, heap base (`sbrk(0)`).
   * Run the binary **10–15 times back-to-back** (`for i in $(seq 15); do ./bin; done`),
     capture per-run: first/last block time (regime) + all addresses.
   * Correlate: do runs that measure FAST (0.60) share address alignments (page offset,
     4 KB/64 KB/1 MB) with other FAST runs? If layout explains regime, this nails it.
   * Variant: same run but with `setvbuf(stdout, NULL, _IONBF, 0)` and an optional
     `mmap` of the images at a fixed address to *control* the alignment — if forcing a
     specific alignment forces FAST or MID, mechanism confirmed and we can characterize
     which alignments are bad.
2. **Frequency trace inside a FAST or SLOW window** (never captured yet).
   * The regime wanders on seconds–minutes timescales; catch it with a long foreground
     run: `tmp_128m`-style (128 blocks + cpu0 freq sampled every 2–5 ms from a sampler
     thread) for 30–60 min in 10-min foreground segments (bash tool kills background
     processes; nohup does not survive).
   * Per block log: epoch, median, f0 min/avg/max. Also dump /proc/loadavg per block.
   * If a FAST window (0.60 ms) shows f0 > 5.5 GHz → impossible → layout/cycles confirmed
     at high freq. If a SLOW window (1.21–1.27 ms) shows f0 ≈ 3.5–4.4 GHz → SLOW is
     mostly frequency; if f0 ≈ 5.5 GHz → SLOW is a high-cycle-count state (layout or
     sustained power state).
3. **Long-idle frequency plateau** (was aborted mid-run; resume):
   * `./tmp_128r 300000` (≈8.5 min) and ideally `./tmp_128r 600000` (≈19 min),
     foreground, redirect to file. Expect: if the plateau deepens to ~3.5 GHz after
     ≥10 min idle, SLOW = pure frequency on MID layout (4.40 M / 3.5 GHz = 1.26 ms).
   * 2 s and 60 s gaps both gave the identical 4.38 GHz plateau — need the long data
     point to close this.
4. **SLOW-window replication with sampler**: run `tmp_128i`-style (12-block sweep × 20,
   no warmup — the structure that produced sustained SLOW at 15:27) **with** a 2–5 ms
   cpu0 frequency sampler. If it goes SLOW again this time, the frequency trace inside
   answers §8.3 of the report (why it stayed SLOW for 35 s).

## P1 — pin down the residual algorithmic effects

5. **Per-keypoint outlier dump** (deterministic 3–3.5× slow keypoints at drange=128;
   x = 99, 348, 441, 240, 256, 544, …):
   * Extend `tmp_128g` (per-kp rdtsc) to print (x, y, mrow, i_start, i_end, median_ticks,
     p95_ticks) for the slowest 50 keypoints, plus the 4 KB page boundaries each kp's
     image window crosses (left/right rows involved).
   * Tests to run on the dump: y-correlation (rows near block edges from makePair's 40
     random blocks?), row-parity, page-crossing count, kp-neighborhood effects.
   * Then read `src/SparseStereoBM_AVX512.cpp` against the identified pattern (the 225
     (m,n) pair loop at drange=128, 64-byte vector chunks, `if(k.drange==0)continue`).
6. **Resolve cfg c vs tmp_128g profile discrepancy** (144: 0.797 vs 0.624; 208: 0.975 vs
   1.382): run both structures back-to-back in ONE process (like tmp_128j did for base
   vs alloc) so regime is identical, and compare per-block. If the gap persists in one
   process, it is instrumentation (rdtsc) or structure, not regime.
7. **Tail values 192–240 ≈ 0.99–1.03 ms**: classify as genuine (working-set grows with
   ndisp? s16 buffer fixed at 128 → check kernel for ndisp>128 overflow paths) or regime
   mix. `grep` the AVX512 kernel for `drange>128` handling; check `overflow_possible`.

## P2 — environment / reporting

8. **Locate or reconstruct original bench raw data** (`benchmarks/` — files missing).
   If unrecoverable, re-run `tests/bench_avx512.cpp` once, with: CCD0 pinning, per-ndisp
   warmup, regime tagging (first-after-idle block flagged), 3+ reps per ndisp. This
   directly re-measures the original "spike" under controlled conditions.
9. **CCD1 note**: CCD1 cores run ~5.33 GHz vs CCD0 ~5.5+ GHz (measured); document that
   CCD1 results are ~3 % slower. Bench should pin to CCD0 or state the CCD.
10. **Update `report_avx512.md` / `TODO.md`** with the final conclusions:
    * 128 spike = machine-state effect (three regimes: 0.60 / 0.78–0.80 / 1.21–1.27 ms),
      not intrinsic to drange=128.
    * Post-idle frequency dip: first load after ≥2 s idle runs at ~4.38 GHz → +26–31 %
      (1.00 ms); plateau for 2 s–60 s identical; long-idle behavior pending (item 3).
    * L2 residency/refill, realloc, SMT, host cron, preemption, /proc/stat artifacts —
      all refuted (report §5).
    * Residual real effects: ~15 % per-position cost at 128; deterministic per-keypoint
      outliers 3–3.5× (item 5).

## Measurement rules (do not re-learn these)

* Build: `g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vl -mavx2 <f>.cpp -o <b>
  $(pkg-config --cflags --libs opencv4) -Iinclude -Lbuild_avx512 -lSparseStereoBM -ltbb -pthread`;
  run: `LD_LIBRARY_PATH=build_avx512 taskset -c 0 ./<b>`.
* sysfs freq path: `/sys/devices/system/cpu/cpuN/cpufreq/scaling_cur_freq` (with `cpu/`!)
  — the old typo `cpu0/` silently returns -1.
* APERF window <100 ms: sample at 2–5 ms; never read cpuN's freq from a process on
  another CPU.
* Never use `/proc/stat` for busy%/preemption (tickless HZ=1000 breaks jiffies).
* rdtsc = wall time (4.29 GHz TSC), not cycles.
* Idle cores read ~2982 MHz; "active" = >4.5 GHz.
* Foreground only (background/nohup get killed by the bash tool); large timeouts;
  redirect stdout to file (buffered ~4 KB).
* `<fstream>`/`<thread>`/`<sstream>` includes; join std::threads; size_t counters.
* Median of 9 rounds × 20 iterations per block is the standard block metric.

## Files of record

* `REPORT_128spike.md` — full findings (read first).
* `tmp_128.cpp`…`tmp_128r.cpp` — experiment sources (r = idle/frequency test;
  q = per-core; o/p = L2 eviction/fill; l = address probe; m/k = samplers).
* `/tmp/pginfo.cpp` — page-map dump pattern (reuse for item 1).
* `/tmp/amd-pstate.c` — kernel 7.0 amd-pstate source (EPP autonomous; APERF-based stats).
* `src/SparseStereoBM_AVX512.cpp`, `tests/bench_avx512.cpp`, `benchmarks/report_avx512.md`.
