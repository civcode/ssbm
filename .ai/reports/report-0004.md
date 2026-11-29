# Report 0004 — approved matching correctness

**Tier 2: completed.** Input `1db8ecb0b0af8a2fea6f4f9c87e4745d10c89d15`; validated source and golden revision `0c77fbeaeb3fa8cbb5fb88a8fd7f3d08a9b31f0d`. Golden-only migration commit `517c67f` precedes the added regression/README commit. Known-good is limited to the configurations and tests below. Checkout `~/workspace/ssbm`; raw evidence under ignored `out/handoff-0004/` (verified with `git check-ignore`). Prior archives and unrelated untracked `.env` preserved.

Ryzen 9 9950X, Linux 7.0.0-44-generic x86-64, GCC 13.3.0, CMake 3.28.3, OpenCV 4.6.0, TBB 2021.11.0; affinity allowed 0-31, benchmark processes pinned CPU 0, sequential one application thread. Release `-O3 -DNDEBUG`, C++17. Default FULL SAD, SSE2/AVX2 REGISTER, AVX512 PAIR, AVX2 Sobel PACK, AVX512 NARROW verified in CMake cache and printed by executable. No host settings changed.

## Validation and fixtures

Sequential AVX2+AVX512 ON, SSE-only both OFF, TBB both ON, plus sequential legacy narrow controls (SSE2/AVX2 REGISTER OFF, AVX512 LEGACY, both Sobel options OFF) built successfully. Native regression printed scalar, SSE2, AVX2 and AVX512 on enabled builds; SSE-only printed scalar/SSE2. Initial CTest before migration: each Release config **3 passed, 8 failed, 0 skipped**, all eight expected golden comparisons; targeted ASan/UBSan **3 passed, 4 failed, 0 skipped**, the four stale SAD goldens. Logs retain the full diffs. No sanitizer diagnostics observed.

Independent `tests/check_corrected_goldens.sh` generated eight files per build from `sad31_oracle`/`MatchingOracle.h`; production output agreed **8/8** for each of sequential, SSE-only, TBB and legacy controls, 32/32 comparisons. Only after this, the 16 seq/tbb expected files were copied from corresponding **oracle** outputs, not production stdout. Edge and flush goldens were unchanged; flush still expects -20. Final CTest after migration and expanded regression: sequential, SSE-only, TBB and legacy each **11/11 passed, 0 failed/skipped**. Debug sequential AVX2+AVX512 ASan/UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`) targeted `simd_baseline|edge|sad31|sad17|flush_repro` **7/7 passed, 0 failed/skipped**.

Explicit checks include: full 32-bit subpixel costs and low-16 scratch, guard and exact right footprint; a newly added 32-wide fixture has full costs `[130592,130848,131104,130592,130848,131104,130336]`, full winner slot 6 vs wrapped winner slot 2, and all actual backends must choose the full winner. Per-pixel Sobel oracle covers true fourth row, SIMD/tail transitions and odd dimensions, representative `ftzero` through 255. Independent raw/prefiltered matcher oracle plus explicit prefilter-versus-operator checks run in both seq/TBB builds. Minima tests cover empty/singleton/flat, endpoints, nonflat/equal plateaus and equal zero competitors; uniqueness checks 14% vs strict 15% and zero tie/unique zero. Matcher fixtures cover 8/shift7, 120/shift119 and exact inclusive left-edge shift, plus direct AVX calls where supported. Expanded SAD test now exercises all tail counts 1..15 both alone and after a 16-wide prefix, row ends and reverse-style geometry, including ASan/UBSan. No guard-page or poisoned-parent test: ASan does not prove absence of logical ROI overreads inside an allocated parent. Source inspection: partial SAD uses exact 8-byte load for count 8 and `memcpy(count)` otherwise; subpixel exact-width loads and guards retain low-bit scratch while selecting using full costs.

## Golden change accounting

Each row contains 271 points, numeric comparison (signed zero treated equal): changed / valid→invalid / invalid→valid / changed valid values. Detailed indices and examples are in `golden-changes.txt` in the local archive. Seq/TBB non-prefilter rows are identical.

| fixture | seq | TBB |
|---|---:|---:|
| base | 15 / 0 / 15 / 0 | 15 / 0 / 15 / 0 |
| sub | 46 / 0 / 15 / 31 | 46 / 0 / 15 / 31 |
| pre | 18 / 1 / 15 / 2 | 27 / 0 / 26 / 1 |
| sub_pre | 58 / 1 / 15 / 42 | 27 / 0 / 26 / 1 |
| sad31 | 16 / 0 / 16 / 0 | 16 / 0 / 16 / 0 |
| sad31_sub | 57 / 0 / 16 / 41 | 57 / 0 / 16 / 41 |
| sad17 | 15 / 0 / 15 / 0 | 15 / 0 / 15 / 0 |
| sad17_sub | 50 / 0 / 15 / 35 | 50 / 0 / 15 / 35 |

For example base point 0 `(16,16)` was invalid and now is zero: the old rounded-down 16-wide left-border range was zero, whereas the inclusive exact range contains candidates. Sub point 24 changes from 0.75 to zero; oracle confirms the corrected whole algorithm, but attribution of each changed value to one individual rule was not isolated. Sequential prefilter now actually uses filtered images, while old sequential goldens used raw images; old TBB prefilter already used filtered images but its Sobel fourth row changed. Other authorized differences can interact: full-precision subpixel, true fourth Sobel row, corrected prefilter dispatch, distinct plateau minima, strict integer 15%/zero-tie uniqueness, and exact candidate count/inclusive border. The table is not a per-rule causal decomposition.

## New baseline

Sequential Release `taskset -c 0 ./build_0004_seq/simd_baseline --bench MODE BACKEND 15 RANGE 30`; 640x480, 1000 deterministic points, seed 987654321, two warmups; **3 fresh alternating processes** per comparison. AVX2/AVX512 alternate at range 120; other cases repeat fresh processes. `ms/pass median [min,max]`; matcher checksum and valid count after 30 passes. `S/N/R/X` = independent oracle searched/no-minimum/reverse/reverse-rejected per pass; benchmark asserts full production/oracle result equality. These are oracle decision counts, not instrumented production counters.

| mode / range | backend | ms/pass | checksum / valid | S/N/R/X |
|---|---|---:|---:|---:|
| matcher / 112 | AVX512 | .88994 [.87776,1.12912] | 1068780 / 634 | 1000/0/520/366 |
| matcher-sub / 112 | AVX512 | .69891 [.69800,.71622] | 1068210 / 634 | 1000/0/520/366 |
| matcher-pre / 112 | AVX512 | .71850 [.71342,.73760] | 1198500 / 606 | 1000/0/577/394 |
| matcher-sub-pre / 112 | AVX512 | .74406 [.73880,.74431] | 1198980 / 606 | 1000/0/577/394 |
| matcher / 120 | AVX512 | .92749 [.91732,.94777] | 1236180 / 622 | 1000/0/546/378 |
| matcher / 120 | AVX2 | 1.06017 [1.02852,1.06384] | 1236180 / 622 | 1000/0/546/378 |
| matcher-sub / 120 | AVX512 | .94720 [.93640,.97625] | 1235430 / 622 | 1000/0/546/378 |
| matcher-sub / 120 | AVX2 | 1.05977 [1.05765,1.06369] | 1235430 / 622 | 1000/0/546/378 |
| matcher-pre / 120 | AVX512 | .97162 [.95283,.97577] | 1554090 / 627 | 1000/0/572/373 |
| matcher-pre / 120 | AVX2 | 1.08215 [1.07176,1.08957] | 1554090 / 627 | 1000/0/572/373 |
| matcher-sub-pre / 120 | AVX512 | .97930 [.97588,.98446] | 1553790 / 627 | 1000/0/572/373 |
| matcher-sub-pre / 120 | AVX2 | 1.12104 [1.11834,1.12349] | 1553790 / 627 | 1000/0/572/373 |
| matcher / 128 | AVX512 | .74180 [.73303,.76259] | 1249530 / 607 | 1000/0/543/393 |
| matcher-sub / 128 | AVX512 | .76492 [.76387,.79329] | 1248780 / 607 | 1000/0/543/393 |
| matcher-pre / 128 | AVX512 | .77501 [.77299,.80068] | 1514820 / 594 | 1000/0/586/406 |
| matcher-sub-pre / 128 | AVX512 | .80178 [.80126,.81663] | 1515420 / 594 | 1000/0/586/406 |

Low-level 3 fresh alternating runs x 100 passes; same seed, AVX2 then AVX512. SAD uses exact range; subpixel width 32, Sobel window argument 15. Whole-image Sobel hash outside timed region, valid=0 throughout.

| operation | AVX2 | AVX512 | checksum |
|---|---:|---:|---:|
| SAD 15/120 | .30061 [.29515,.30114] | .22756 [.22740,.23316] | 3840743700 |
| SAD 15/128 | .20400 [.20358,.20417] | .08995 [.08957,.08997] | 3834787000 |
| subpixel 32/128 | .05686 [.05651,.05692] | .04763 [.04750,.04778] | 3822217400 |
| Sobel 15/128 | .01297 [.01295,.01301] | .00890 [.00857,.00904] | 10869013096196188012 |

The 120 range invokes an exact 8-candidate tail, unlike 128; workload placement also differs, so the timing difference is not an isolated tail-cost measurement. Corrected Sobel does additional fourth-row loads, but no controlled same-semantics isolated load-cost measurement was made. Matcher 112 timings exhibit substantial variation; do not infer that adding subpixel makes matching faster.

A supplementary old/new comparison used the preserved `build_0003_final_default` executable and its own linked shared library, built and validated in handoff 0003 at pre-D `35d5a81753f4c9d89d1435bf1b1d0d6a7d81a7a8`; no stale build was rebuilt. Three alternating fresh processes x 50 passes, AVX512 15/128: old/new matcher .86666 [.66708,.87001] / .80027 [.73458,.95809], checksum 2082550 / valid 607 in both; matcher-sub .69067 [.68758,.69598] / .75327 [.75171,.75512], old checksum 2074000 vs new 2081300, valid 607. Semantics and work differ, ranges overlap for matcher, and this is not a bit-exact acceleration comparison. Old reverse-check count was not independently reconstructed; only new oracle counts above are verified. Old sequential prefilter was raw and is not a prefiltered equivalent.

AVX2-only build, visualization smoke test, guard pages and full benchmark matrix omitted; selected configurations and legacy controls cover the requested integration subset. No background process left running; no GitHub Actions or privileged changes. Hardware test execution was below the 30-minute budget.
