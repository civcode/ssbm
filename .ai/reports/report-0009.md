# Report 0009 — sequential software-timer diagnostics

**Tier 2: completed.** Tested source `ed3667cc01bd40f0b0ffab3715e9caa2b949644f`; no source/default changes were needed. Known-good is limited to the stated configurations and checks. Profile remains **OFF by default**. Checkout `~/workspace/ssbm`; raw logs and binaries in Git-ignored `out/handoff-0009/` (verified). Earlier archives and unrelated untracked `.env` preserved; no golden changes.

Ryzen 9 9950X, 16 cores/32 logical CPUs; Linux x86-64 7.0.0-44-generic; GCC 13.3.0, OpenCV 4.6.0, TBB 2021.11.0. Affinity available 0-31, measurements pinned CPU0, sequential one application thread. Release `-O3 -DNDEBUG -std=gnu++17`, per-source AVX2/AVX512 flags; no `-march=native`. Detector and regression confirmed actual AVX2 and AVX512. Existing FULL SAD, exact AVX2 ON, eight-only OFF, AVX512 sliding/wide ON, fixed/bounded OFF, scratch OFF, reverse ON, subpixel REGISTER/PAIR and Sobel PACK/NARROW defaults retained. No machine settings changed.

## Validation

Fresh sequential NORMAL (`SSBM_MATCHER_PROFILE=OFF`) and DIAG (`ON`) each passed **11/11 CTest** and **8/8** independent corrected golden comparisons. Normal SSE-only, AVX2-only and TBB builds each passed **11/11** and **8/8** respectively. No failures/skips. Debug DIAG ASan/UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`) passed targeted `simd_baseline|edge|sad31|sad17|flush_repro` **7/7**, plus an instrumented matcher-sub-pre 15/120 run with oracle equality and checked stage counts. Standalone `tests/matcher_profile_check.cpp` passed optimized `-O3 -UNDEBUG` and ASan/UBSan `-O1 -g -no-pie`.

`SSBM_BENCH_PROFILE=1` was rejected with exit 1 in an OFF build and in a separately built profile-ON TBB executable, as intended. DIAG without a request remains usable. NORMAL baseline object has no `steady_clock::now`, `ProfileData`, or stage timer symbols (`nm -C`); timers/counters and internal observer argument are compiled out under the source `#if`. DIAG object references `steady_clock::now` and its internal `matchRange` accepts an observer. No public interface/layout changes. Normal performance measurements below use the OFF build; DIAG stage replay is sequential only.

## Same-workload elapsed time

Each row: 640x480/1000 deterministic keypoints, seed 987654321, placement 128, two warmups, pinned CPU0, **three fresh alternating processes x 50 passes** in NORMAL, DIAG without request, DIAG instrumented order. Median [min,max] ms/pass. Every process checks full production output against independent oracle; checksum/valid and oracle decisions agree across modes. `S/N/R/X` are oracle searched/no-minimum/reverse/reverse-rejected per pass, not production counters.

| backend / mode ws/range | NORMAL | DIAG no observer | DIAG instrumented | checksum / valid | S/N/R/X |
|---|---:|---:|---:|---:|---:|
| AVX512 matcher 7/24 | .10670 [.10208,.10968] | .09932 [.09804,.09946] | .18923 [.18867,.19492] | 1210800 / 644 | 1000/0/591/356 |
| AVX512 matcher 15/120 | .57486 [.57088,.57544] | .55816 [.55769,.56429] | .66115 [.66089,.66366] | 1912050 / 605 | 1000/0/542/395 |
| AVX512 matcher 15/128 | .53419 [.53231,.53535] | .51740 [.51658,.51914] | .60827 [.60751,.60879] | 2082550 / 607 | 1000/0/543/393 |
| AVX512 sub-pre 15/120 | .64843 [.64652,.64844] | .62607 [.62384,.62661] | .75386 [.74965,.75698] | 2197050 / 586 | 1000/0/584/414 |
| AVX512 sub-pre 31/128 | .79525 [.79202,.79602] | .76980 [.76810,.77081] | .87270 [.86986,.87285] | 1891200 / 735 | 1000/0/445/265 |
| AVX2 matcher 15/120 | .75043 [.74800,1.14221] | .72912 [.72743,1.17293] | .82278 [.82101,.82459] | 1912050 / 605 | 1000/0/542/395 |
| AVX2 sub-pre 15/120 | .84150 [.83802,.85384] | .81410 [.81281,.81508] | .92360 [.92194,.92491] | 2197050 / 586 | 1000/0/584/414 |
| AVX2 sub-pre 31/128 | 1.55852 [1.55850,1.56685] | 1.53968 [1.53774,1.54373] | 1.64023 [1.64020,1.64138] | 1891200 / 735 | 1000/0/445/265 |

DIAG no-observer medians differ from NORMAL even before instrumentation, so the wall differences cannot all be ascribed to timer calls; different compilation/layout and normal timing variability may matter, but the cause is not established. Instrumented minus NORMAL medians range about .072–.105 ms/pass (about 5–16% in these larger cases), and .083 ms/about 77% for 7/24. AVX2 raw 15/120 has broad NORMAL/DIAG-no-observer spreads. Do not treat these as exact production overhead corrections or speedup measurements.

## Diagnostic stage timings

The same instrumented processes, **ms/pass median [min,max]**, include per-scope timer overhead and may perturb generated code, caches and branch behavior. Prefilter stage wraps both images once per pass, when enabled. `F-SAD`, `F-min`, `R-SAD`, `R-min`, `sub` mean forward SAD/minimum, reverse SAD/minimum, subpixel. A dash means zero calls. Times and unassigned wall are not independent uninstrumented production measurements.

| case | prefilter | F-SAD | F-min | R-SAD | R-min | sub | unassigned wall |
|---|---:|---:|---:|---:|---:|---:|---:|
| AVX512 raw 7/24 | — | .04088 [.04084,.04157] | .05581 [.05574,.05909] | .02313 [.02312,.02334] | .01332 [.01329,.01349] | — | .05609 [.05568,.05743] |
| AVX512 raw 15/120 | — | .14308 [.14285,.14411] | .35349 [.35323,.35355] | .07532 [.07517,.07574] | .03003 [.02996,.03007] | — | .05956 [.05929,.06026] |
| AVX512 raw 15/128 | — | .09264 [.09253,.09276] | .37644 [.37530,.37704] | .04793 [.04783,.04801] | .03187 [.03180,.03196] | — | .05942 [.05936,.05967] |
| AVX512 sub-pre 15/120 | .05655 [.05606,.05934] | .14397 [.14377,.14583] | .32434 [.32353,.32660] | .08142 [.08142,.08255] | .03291 [.03258,.03304] | .03226 [.03182,.03250] | .07991 [.07949,.08059] |
| AVX512 sub-pre 31/128 | .05613 [.05591,.05681] | .22718 [.22716,.22788] | .34890 [.34807,.35078] | .09979 [.09957,.09989] | .02668 [.02665,.02671] | .03454 [.03444,.03454] | .07827 [.07672,.07881] |
| AVX2 raw 15/120 | — | .24396 [.24388,.24404] | .35604 [.35477,.35847] | .13250 [.13235,.13263] | .03008 [.03004,.03012] | — | .05966 [.05941,.06043] |
| AVX2 sub-pre 15/120 | .06289 [.06283,.06291] | .24480 [.24451,.24492] | .32445 [.32416,.32496] | .14255 [.14248,.14289] | .03274 [.03272,.03280] | .03641 [.03635,.03650] | .07939 [.07874,.08043] |
| AVX2 sub-pre 31/128 | .06404 [.06382,.06412] | .75243 [.75144,.75291] | .34566 [.34552,.34601] | .33486 [.33471,.33519] | .02642 [.02638,.02653] | .04022 [.04017,.04029] | .07668 [.07641,.07801] |

Stage calls/pass: F-SAD=1000 and F-min=1000 in every row; R-SAD and R-min equal the **R** count in the elapsed table (591, 542, 543, 584, 445 respectively); prefilter=1 for sub-pre rows and 0 for raw; subpixel equals valid count (586 or 735) for sub-pre and 0 for raw. Instrumented benchmark verifies these against independent oracle counts. Across all runs, empty-scope **wall** was 31.50–32.16 ns and empty-scope **measured** 15.73–16.09 ns (per-case medians and spreads archived). This calibration is indicative only; no per-stage subtraction has been made. Unassigned wall includes allocation/scratch, geometry, dispatch, output/checksum, timer bookkeeping and other residual—not an isolated algorithm stage.

## Assessment

The diagnostic forward-minimum interval is consistently the largest single measured stage for representative AVX512 15/120 and 15/128, and exceeds either forward or reverse SAD interval by a margin larger than individual timer calibration; even their combined measured SAD intervals remain below forward minima in those cases. That is useful prioritization evidence, **not** an exact production-time percentage. For AVX2 31/128, combined SAD intervals dominate, so a forward-minimum change would not address every workload. The tiny 7/24 case has instrumentation comparable to its uninstrumented wall and cannot support precise component ranking. The prefilter/subpixel intervals are smaller in this subset, though their relative contributions and no-observer differences remain uncertain.

Recommendation: if the Human User wants further integration optimization, investigate **one narrowly scoped forward-minima experiment** with independent plateau/tie/flat-curve oracles and same-revision uninstrumented pipeline benchmarks across both AVX512 15/120–128 and AVX2 31/128; retain corrected semantics and compare end-to-end, not diagnostic timer percentages. Otherwise the current tested baseline is a defensible point to end this phase and begin user-authorized release-candidate validation. This turn makes no new ISA or algorithm change and does not claim release readiness. `perf` remained unavailable as recorded in report 0008; no permissions or host controls were changed.

No TBB stage attribution, broad matrix, reverse-OFF diagnostic control, full guard matrix or privileged profiling attempted. Hardware test/benchmark execution was well below 30 minutes; no safety stop signal or agent-started background process.
