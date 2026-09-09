# AVX-512 ndisp=128 Timing Spike — Investigation Report

Date: 2026-09-09 (CEST) · Project: `/home/chris/tmp/pi-agent-test/ssbm-final`
Status: **investigation paused at user request** — see `TODO_NEXT.md` for the next session.

---

## 1. Problem

In the full SparseStereoBM benchmark (`report_avx512.md`), the AVX-512 build shows an
anomalous cost at `ndisp = 128`: **~1.19–1.21 ms** while neighbors (112, 144) are
**~0.62–0.69 ms**. AVX2 is smooth across the sweep; SSE shows a milder bump.
Question: is the 128 spike an algorithmic property of `drange = 128`, or an
environmental effect (frequency/P-state, preemption, cache state, host activity)?

## 2. Environment (verified)

| Item | Value |
|---|---|
| CPU | AMD Ryzen 9 9950X (Zen5), 16C/32T |
| CCD layout | CCD0 = cpu0–7 + cpu16–23 · CCD1 = cpu8–15 + cpu24–31 |
| Caches (cpu0) | L1D 48KB · L1I 32KB · **L2 1MB** (per core) · L3 32MB (per CCD) |
| Kernel | 7.0.0-31-generic (Ubuntu) |
| Governor / EPP | `amd-pstate-epp`, `powersave`, EPP `balance_performance` |
| Max frequency | ~5.75 GHz; sustained busy ~5.4–5.7 GHz |
| Idle core frequency | ~2982 MHz (balance_performance keeps idle cores ~3 GHz) |
| Privilege | no root, no MSR, no perf (paranoid=4); only `scaling_cur_freq` (APERF-based) |
| TSC | ~4.29 GHz invariant → `rdtsc` = wall time, **not** core cycles |
| HZ | `CONFIG_HZ=1000`, `CONFIG_HZ_PERIODIC` **not** set (tickless) |
| Sandbox | bwrap `--unshare-pid --unshare-user --cap-drop ALL`; host journal visible |
| Pining | all test binaries `taskset -c 0` |

Measurement caveats (burned into the bones this session):

* `scaling_cur_freq` = APERF average, empirical window **<100 ms**; trustworthy at 2–5 ms
  sampling. Reading cpuN's freq from a process running on another CPU is unreliable
  (the APERF MSR is read on the executing CPU).
* `/proc/stat` jiffies are **unreliable** here (tickless HZ=1000: 100 %-busy cpu0 reads as
  ~10–20 %). Never use it for busy% / preemption detection.
* `rdtsc` measures wall time at 4.29 GHz, not core cycles.
* bash tool kills background processes (process-group kill); `nohup` does **not** survive.
  Long experiments must run in the **foreground** with a large timeout.
* stdout redirected to a file is fully buffered (~4 KB) — no live progress.
* Known bug in old test files: sysfs path typo `cpu0/cpufreq` (missing `cpu/`) in
  `tmp_128.cpp`, `tmp_128d.cpp`, `tmp_128f.cpp` → all their "freq = -1" data is void.

## 3. Test harness (common to tmp_128* binaries)

* Synthetic 640×480 8-bit image pair, fixed seed `987654321`, 40 random block shifts
  (20–90 × 16–60 px, dx ∈ [−48, +48]).
* 1000 random keypoints, seed `^0xA5A5A5A5`, x,y ∈ [8, 632] × [8, 472].
* `ndisp = 128` → `drange = (x − 7) & ~15` capped at 128 (most kp at 128; some at 96/112;
  a few at 0 → skipped).
* **128 block** = median of 9 rounds × 20 iterations × 1000 kp of
  `computeSADvector_AVX512` (with per-iteration 512 B memset of `s32`).
  ≈ 141 ms per block in the MID regime.
* Working set: images 614 KB (2 × 300 KB) + kp 20 KB + s32/s16/diff ≈ **~700 KB < 1 MB L2**.
* Per-kp traffic at drange=128: ≈28.8 KB image reads + ≈115 KB sad16 L1 R/W ≈ 144 KB
  → ≈144 MB per pass; unique image set 614 KB.
* Build: `g++ -O2 -std=c++17 -mavx512f -mavx512bw -mavx512vl -mavx2 <f>.cpp -o <b>
  $(pkg-config --cflags --libs opencv4) -Iinclude -Lbuild_avx512 -lSparseStereoBM -ltbb -pthread`;
  run with `LD_LIBRARY_PATH=build_avx512 taskset -c 0 ./<b>`.

## 4. The main phenomenon: three timing regimes

The **same binary, same data, same structure** measures three stable values:

| Regime | ms per 128 block | cycles/pass @ 5.5 GHz | cycles/pass @ 4.38 GHz |
|---|---|---|---|
| **FAST** | 0.602–0.612 | ~3.33–3.43 M (~3330–3430/kp) | — |
| **MID**  | 0.757–0.806 | ~4.2–4.40 M (~4320–4400/kp) | ~3.3–3.4 M |
| **SLOW** | 1.21–1.27 | ~6.7–7.0 M (~6700–7100/kp) | ~5.3–5.6 M |
| (post-idle block) | 0.988–1.008 | — | **~4.33 M (measured, = MID)** |

Regime observations (2026-09-09 CEST):

| Time | Run | 128 value | Regime |
|---|---|---|---|
| 14:07 | Part A/B (interleaved / tri-kernel, warmup) | bimodal 0.606–1.238; Part B 0.7801 | mixed |
| 14:08 / 14:14 | tmp_128b r1 / r4-5 | 0.79 / 0.605 | MID → FAST |
| 14:28 | cfg c/d (12-block sweep, no warmup, no sampler) | 1.211 | SLOW |
| ~15:05 | tmp_128c Phase 2 (1000-kp passes, 60 s) | 0.777 | MID |
| 15:19 | tmp_128h (30×128, no sampler) | 0.783–0.785 | MID |
| 15:27–28 | tmp_128i (12-block × 20 reps) | **1.265–1.271, all 20 reps** | SLOW (sustained 35 s) |
| 15:37 | tmp_128j (6-variant bisection) | base 0.602 · alloc 0.782 · pre4 0.601 · pre4a 0.607 · pre128 0.603 · sweep 0.602/0.779 | FAST + MID |
| 15:41 | tmp_128j base re-run (30×128) | 0.804–0.806 | MID |
| 15:42–46 | tmp_128k (30×128 + 2 ms sampler, 4 min) | 0.776–0.797, f0 5491–5646 | MID |
| 15:46 | tmp_128i re-run (same structure as 15:27!) | **0.6078–0.6118** | FAST |
| 15:47–48 | tmp_128l (address probe, base vs alloc) | both 0.778–0.783, identical heap layout | MID |
| 15:49+ | tmp_128n (614 KB probe + block) | probe ~71 µs, block 0.784 | MID |
| 16:04–14 | tmp_128m r1 (32-core 5 ms sampler, 10 min, 4287 blocks) | 0.7748–0.7858, f0 5582–5669, f16max 2982 | MID (sustained) |
| 16:29 | tmp_128o/p (evictor / fill sweeps) | 0.773–0.779 | MID |
| 16:35 | tmp_128q (per-core) | 0.773–0.786 (CCD0), 0.807–0.810 (CCD1) | MID |
| 16:4x | tmp_128r sleep=2000 / sleep=60000 | see §6.5 | MID + post-idle |

Key cross-run facts:

* **Identical structure gives different regimes at different times** (tmp_128i: SLOW at
  15:27, FAST at 15:46) → regime is machine/process state, not code structure.
* **Within one run the regime is stable** (tmp_128i 240 blocks uniform SLOW; tmp_128m 4287
  blocks uniform MID; tmp_128r phases uniform).
* The original bench's 1.19–1.21 ms at 128 = a **SLOW-regime measurement**, not an
  intrinsic algorithmic spike.

## 5. Hypotheses REFUTED (with evidence)

1. **Frequency drop during slow blocks (original theory).** Ruled out for the traced slow
   blocks: APERF window <100 ms, and all frequency-traced slow blocks read 5.4–5.67 GHz.
   (Caveat: the early "frequency dead" conclusion was based on runs where a *different*
   ndisp was slow or the sysfs path was broken — §7.1.)
2. **Per-block vector reconstruction (realloc) penalty.** REFUTED — `tmp_128l` measured
   base (vectors allocated once) vs alloc (vectors allocated per block) **simultaneously**:
   identical times (0.778–0.783) and identical heap layout (kp `…6260`, s32 = kp+0x4E30,
   s16 = s32+0x210, left `…40`, right = left+0x155000). The 15:37 "30 % realloc penalty"
   was regime drift within seconds.
3. **L2 residency / eviction of the 614 KB image set.** REFUTED this session:
   * `tmp_128o` (1 MB evictor read before each block, 30 blocks): block 0.7735 before **and**
     after eviction — zero effect.
   * `tmp_128p` (fill sweep 0→2048 KB before each block): probe 69.8–76.2 µs, block
     0.775–0.779 — zero effect even with 2× the L2 flushed.
   * Sustained MID for 10 min (4287 blocks) despite the working set fitting in L2.
   → The 128 block's timing is **insensitive to L2 contents**. L2 residency is not the
     regime mechanism.
4. **Page duplication / COW / file-backed pages.** REFUTED — `/proc/self/maps` shows the
   images in one normal anonymous private `rw-p` 608 KB heap region (both image pointers
   inside it). No shared mappings.
5. **SMT sibling interference.** Ruled out — cpu16 reads ~2982 MHz (idle) in all traced
   MID runs; per-core comparison `tmp_128q`: cpu0 ≈ cpu16.
6. **Host services / cron interference.** Ruled out — journal checked at every slow-block
   timestamp (15:15–15:40 window in detail): only trivial cron/sysstat/anacron/cups jobs,
   none correlated. The apparent ":27 every hour" SLOW coincidence (14:28, 15:27) was
   **my own run times**, not host jobs (14:20–14:35 and 15:20–15:35 journal windows are
   identical and trivial).
7. **Preemption under sustained load.** Ruled out — `tmp_128c` Phase 1 (60 s continuous
   spin): 125,000–126,600 iterations per 100 ms (±0.6 %), perfectly uniform; Phase 2
   (60 s): 77,192 passes, q50 0.7768, max 1.035 ms, zero passes >1.2 ms.
8. **DRAM bandwidth / memory ceiling as intrinsic cause.** The ~700 KB working set fits in
   L2, so DRAM latency should be irrelevant in principle. (A DRAM/L3 *residency* variant
   of SLOW is not fully excluded — §8 — but L2 eviction specifically is dead.)
9. **Per-kernel structural anomaly at drange=128.** 225 (m,n) pairs, no remainder;
   `tmp_align` single-keypoint sweep: ~6–7 ns/disp roughly flat; Part B tri-kernel sweep:
   128 = 0.7801 (smooth). The spike is not intrinsic to the kernel's 128 code path.
10. **Cache-line straddling for per-keypoint outliers.** Ruled out for the deterministic
    3–3.5× slow keypoints (x = 99, 348, 441, 240, 256, 544, …).

## 6. New findings (this session)

### 6.1 Cache topology (measured, not assumed)
`/sys/devices/system/cpu/cpu0/cache/index*`: L1D 48 KB, L1I 32 KB, L2 **1 MB** unified,
L3 32 MB unified, 64 B lines. (L1D is 48 KB, not the 32 KB often assumed for Zen.)

### 6.2 L2 eviction experiments — no effect (see §5.3)
Evictor read of 1 MB takes only ~24 µs (it stays L2/L3-resident itself), yet the following
block is unchanged (0.7735). 2 MB fill sweep: same. **L2 contents do not move block time.**

### 6.3 Per-core comparison (`tmp_128q`)
* CCD0 cores (0, 1, 4, 16, 17, 20): 0.773–0.786 ms.
* CCD1 cores (8, 24): 0.807–0.810 ms (**+3.3 %**), core freq 5.33 GHz vs 5.55–5.57 GHz.
→ CCD1 runs at a lower frequency than CCD0; the ~3 % penalty matches the frequency ratio.
All regime analysis should stay on CCD0 (cpu0).

### 6.4 Frequency behavior around idle (`tmp_128r`, the key new result)
Structure: A = 20 continuous blocks · B = 8 blocks with an idle gap before each ·
C = 20 continuous blocks.

**sleep = 2000 ms:**
```
A: 0.7954–0.7974 ms  @ 5528–5549 MHz        (continuous, MID)
B: 1.0070–1.0085 ms  @ 4371–4430 MHz        (after each 2 s idle)
C: 0.7882–0.7928 ms  @ 5552–5586 MHz        (continuous again)
```
**sleep = 60000 ms:**
```
A: 0.7633–0.7657 ms  @ 5647–5664 MHz
B: 0.9866–0.9886 ms  @ 4376–4379 MHz        (after each 60 s idle)
C: 0.7571–0.7610 ms  @ 5680–5713 MHz
```

Consequences:
1. **A block that starts after idle runs at ~4.38 GHz**, and
   `1.008 ms × 4.37 GHz = 4.40 M cycles/pass` — **identical cycle count** to continuous
   MID (`0.796 ms × 5.53 GHz = 4.40 M`). The post-idle slowdown is a **pure frequency
   effect**, not extra work.
2. The post-idle frequency plateau is **~4.38 GHz for both 2 s and 60 s idle** — identical.
3. Continuous load resumes at full 5.55–5.71 GHz **immediately** (C00 follows B07 with zero
   idle and is already at 5.59 GHz) — the core is not "stuck" low; it is low only while the
   load is fresh after an idle gap.
4. This fully explains the "post-idle block ≈ 1.0 ms" state and gives a third data point:
   the machine has at least two frequency states relevant to our workload:
   **~5.5–5.7 GHz (sustained load)** and **~4.38 GHz (first load after idle)**.

### 6.5 Revised two-factor model (working hypothesis)
Two independent factors multiply:

* **Frequency factor**: load after an idle gap → ~4.38 GHz (measured for 2 s and 60 s gaps)
  → ×1.26–1.31 on block time. (Gap lengths >60 s not yet measured — the 300 s run was
  aborted; 2 s and 60 s gave identical plateaus, but SLOW's 1.21–1.27 ms is *not*
  explained by 4.38 GHz alone: 4.40 M cycles / 4.38 GHz = 1.00 ms, not 1.21–1.27 ms.)
* **Cycle-count factor**: the same code executes **3.33 M** (FAST) vs **4.32–4.40 M**
  (MID) vs **~6.7–7.0 M** (SLOW, if at 5.5 GHz) cycles/pass. Candidate mechanism:
  per-process memory layout (ASLR / allocation order → L1D/L2 set mapping and conflict
  behavior), since the regime is stable within a process's lifetime and varies between
  processes. Not yet proven — §8.

Combination table (ms):

| | 5.5 GHz | 4.38 GHz |
|---|---|---|
| 3.33 M cyc (FAST layout) | **0.605** (observed FAST) | 0.76 |
| 4.40 M cyc (MID layout) | **0.80** (observed MID) | **1.004** (observed post-idle) |
| 7.0 M cyc (SLOW layout?) | **1.27** (observed SLOW) | 1.60 |

Every observed regime value fits one cell of this table. The open questions are which
layout→cycle-count mapping is real and why the SLOW-15:27 run stayed SLOW for 35 s
(see §8).

## 7. Historical analysis notes (carried over)

### 7.1 The sysfs path typo (critical)
`/sys/devices/system/cpu0/cpufreq/scaling_cur_freq` (WRONG) vs
`/sys/devices/system/cpu/cpu0/cpufreq/scaling_cur_freq` (CORRECT).
Wrong path in `tmp_128.cpp`, `tmp_128d.cpp`, `tmp_128f.cpp` → all their frequency data
is -1/void. Early "frequency never dips" conclusions must be re-weighted: they came from
runs where a *different* ndisp was slow, or from broken samplers.

### 7.2 Profile data (128-block medians, ms)
* **cfg c** (12-block sweep, no warmup, no sampler; 14:28 SLOW run):
  64=0.511, 80=0.581, 96=0.612, 112=0.634, **128=1.211**, 144=0.797, 160=0.834, 176=0.895,
  192=0.995, 208=0.975, 224=0.992, 240=0.861.
* **tmp_128g** (per-kp TSC instrumented): 64=0.561, 80=0.584, 96=0.612, 112=0.695,
  **128=1.215**, 144=0.624, 160=0.841, 176=0.901, 192=0.996, **208=1.382**, 224=0.815, 240=1.031.
* **Part B** (tri-kernel, per-ndisp warmup + 2 sysfs reads/round): 128=0.7801, 192=0.7482, 208=1.2325.
* **tmp_128j (15:37 FAST run)**: base 0.6021–0.6034; alloc 0.7811–0.7857; pre4 128=0.6003–0.6017
  (96=0.5582, 64=0.5067); pre4a 128=0.6072 (+10 % at 64/96); pre128 0.6012; sweep first 0.6019,
  tail 0.7781–0.7796.
* The cfg c vs tmp_128g disagreement at non-128 blocks (144: 0.797 vs 0.624; 208: 0.975 vs
  1.382) is **unresolved** — suspected rdtsc-instrumentation interaction with regime.

### 7.3 Per-keypoint outliers
At drange=128, specific x positions (99, 348, 441, 240, 256, 544, …) are deterministically
3–3.5× slower per keypoint in TSC terms. Cache-line straddling does **not** explain them.
A 2.7× per-kp TSC gap was identified as an rdtsc instrumentation artifact. Unresolved:
need (x, y/mrow, median_ticks) dump for the slowest ~50 keypoints; check y-correlation
and 4 KB page-boundary crossings.

### 7.4 Working-set & traffic analysis
Per kp @ drange=128: ≈28.8 KB image reads + ≈115 KB sad16 L1 R/W ≈ 144 KB → ≈144 MB/pass.
Unique image set 614 KB. L1D (48 KB) holds only ~1 kp's worth of image lines at a time,
so per-pass L1→lower-cache miss traffic dominates the cycle budget; where those misses
land (L2 vs L3 vs DRAM) sets the cycle count — **but §6.2 showed block time is insensitive
to L2 contents**, so the actual miss target / mechanism is still open (see §8).

### 7.5 Host environment
bwrap sandbox; host = "oberon". Periodic host jobs: cron (sa1 at :25, anacron at :3x,
crontab list jobs), sysstat-collect every 10 min, cups-browsed hourly — all trivial
workloads. Load average ~1.05–1.18. Firmware-notifier crash loop only at 15:00:40–42
(not correlated with any slow window). No journal events at any slow-block timestamp.
Sandbox PID namespace hides host PIDs (only bwrap/bash/socat visible).

## 8. Open questions (for the next session)

1. **What sets the cycle-count regime (3.33 M / 4.40 M / ~7.0 M cycles/pass)?**
   Leading candidate: per-process memory layout (ASLR/allocation order → L1D/L2 set
   mapping). Testable by running the same binary back-to-back and correlating block time
   with the actual heap addresses (dump via /proc/self/maps like in §6.3 of the pginfo
   experiment). Alternative: a sustained low frequency state (the core failing to ramp
   above ~4.4 GHz for whole runs) — requires frequency traces *inside* FAST and SLOW
   windows (never captured yet).
2. **Frequency after long idle (≥10 min).** The 300 s idle test was **aborted** (user
   stopped it). 2 s and 60 s gaps both give the 4.38 GHz plateau; need ≥300 s (ideally
   ≥600 s) data to know whether the plateau deepens (a ~3.5 GHz state would make
   SLOW = pure frequency on the MID layout: 4.40 M / 3.5 GHz = 1.26 ms).
3. **Why did tmp_128i stay SLOW for 35 s (240 blocks) at 15:27** when tmp_128r shows
   continuous load recovering to full frequency within one block? Either the SLOW run
   was at a lower sustained frequency (never measured — that run had no sampler) or it
   was a high-cycle-count layout. A SLOW-window run **with** a 2–5 ms cpu0 frequency
   sampler would resolve it.
4. **Per-keypoint outliers** (§7.3): dump (x, y/mrow, median_ticks) for the slowest ~50
   keypoints at drange=128; test y-correlation, 4 KB page crossings, and row-parity
   effects in the AVX512 kernel.
5. **cfg c vs tmp_128g profile discrepancy** at 144/208/224 (§7.2) — isolate the rdtsc
   instrumentation effect.
6. **The ~0.99–1.03 ms tail** at 192–240 in several profiles: genuine workload effect or
   regime mix?
7. **Locate or reconstruct the original benchmark raw data** (missing from the project).
8. **CCD1's lower frequency** (5.33 vs 5.5+ GHz): note for the report (run CCD0-only or
   state the CCD); not a blocker.

## 9. Bottom line for the benchmark report (current understanding)

* The AVX-512 "ndisp=128 spike" (1.19–1.21 ms in the original bench) is **not** an
  intrinsic algorithmic anomaly of the 128 code path. It is a **machine-state effect**.
* True standalone 128 cost = **~0.60 ms (FAST layout) or ~0.78–0.80 ms (MID layout)** at
  ~5.5 GHz; **~1.00 ms** when the block is the first load after an idle gap (4.38 GHz);
  **~1.21–1.27 ms** in the SLOW state (mechanism pending, §8.1/8.3).
* A residual **~15 % per-position cost** at drange=128 and **deterministic per-keypoint
  outliers (3–3.5×)** are real microarchitectural effects worth documenting, but neither
  explains the original 2× spike.
* Recommendations for the bench: pin to a CCD0 core, warm up each kernel before timing,
  report per-run regime (first block after idle is ~27 % slower), and never time a single
  128 block in isolation after an idle gap.

## 10. Artifact index

* Test sources: `tmp_128.cpp` … `tmp_128r.cpp` (r = this session's idle test),
  `tmp_128q.cpp` (per-core), plus `/tmp/pginfo.cpp` (page-map probe), `/tmp/amd-pstate.c`
  (kernel source).
* Outputs: `/tmp/out_128{d_c,h,i_bt,j,k,m_r1}.txt`, `/tmp/out_128r_60s.txt`, and prints of
  tmp_128o/p/q/r runs in this session's transcript.
* `TODO.md` (project), `report_avx512.md` (original bench report),
  `src/SparseStereoBM_AVX512.cpp` (kernel), `tests/bench_avx512.cpp` (bench driver).
* Next session: **`TODO_NEXT.md`** (written alongside this report).
