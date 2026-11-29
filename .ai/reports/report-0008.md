# Report 0008 — matcher overhead and high-level dispatch

**Tier 2: completed.** Input `bc6534fce117a506bbe281bf0eb9b067928d7198`; validated source `d5131d93b1ceb300c88de8eb9f9dcf1a30fba40e`. Known-good is limited to stated tests and this workstation. No golden or semantic changes. Checkout `~/workspace/ssbm`; ignored archive `out/handoff-0008/` verified; prior archives and unrelated `.env` preserved.

AMD Ryzen 9 9950X, Linux x86-64 7.0.0-44-generic, GCC 13.3.0, OpenCV 4.6.0, TBB 2021.11.0. Affinity available 0-31. Release `-O3 -DNDEBUG -std=gnu++17`, no `-march=native`; ISA-specific files retain their per-source flags. Previous FULL/exact AVX2/AVX512 sliding+wide, bounded OFF, fixed OFF, subpixel REGISTER/PAIR and Sobel PACK/NARROW defaults preserved. No host settings changed.

## Correctness and portability

Sequential CONTROL `(scratch=0, reverse=0)`, SCRATCH `(1,0)`, REVERSE `(0,1)` and BOTH `(1,1)` each built and passed **11/11 CTest** and **8/8 independent corrected golden comparisons**, zero failed/skipped. Forced `SSBM_FORCE_AVX2=0 SSBM_FORCE_AVX512=0` regression passed in all four, including unconditional high-level AVX2/AVX512 wrapper fallback calls; low-level direct calls were capability-gated. Independent matcher fixtures cover 248/256/264/512 disparities, changing left/right border ranges, raw and filtered images, subpixel on/off, empty points and explicit scalar internal path. Stack 256 and heap >256 behavior is checked. Standalone baseline `tests/matcher_scratch_check.cpp` passed **109093** exhaustive/random plateau/reverse checks in both `-O3 -UNDEBUG` and ASan/UBSan `-O1 -g -no-pie` builds.

Fresh selected `(0,1)` sequential, SSE-only, AVX2-only and TBB configurations each passed **11/11 CTest**, **8/8 oracle comparisons**, and forced-disabled regression. Alternate sequential `(scratch=1, reverse=1)`, both bounded options ON, AVX512 SAD LEGACY and legacy subpixel/Sobel controls also passed **11/11**, **8/8** and forced-disabled regression; forced AVX2 passed. A further both-bounded-ON FULL TBB/scratch-ON build passed **11/11**, **8/8**, and forced AVX2. TBB CONTROL, REVERSE and BOTH comparison builds each passed **11/11**. Debug targeted ASan/UBSan `simd_baseline|edge|sad31|sad17|flush_repro` passed **7/7** for SCRATCH, REVERSE and final selected TBB; SCRATCH was rerun after the added regression, also **7/7**. ASan/UBSan is not a race detector; no TSan run.

Added a second low-level oracle check per case: refill entire SAD output with `0xdeadbeef`, call with null unused SAD16 pointer, verify every value and output guards. This runs in selected, bounded and legacy/fallback builds, covering first chunks, exact tails, edge fallback, scalar own initialization and bounded paths. It does not establish all logical ROI overread safety; earlier helper guard-page coverage remains as described in reports 0005–0007.

Baseline `SparseStereoBM.cpp` compile command in `wrapper-flags.txt` contains no AVX-specific options. Both public wrapper symbols are present in the shared library (`nm -D -C`); their baseline object disassembly contains no AVX instructions in either whole wrapper, including before capability checks. This is evidence for this build/compiler; forced-disabled execution does not prove behavior on physically unsupported CPUs. ISA-specific low-level entries still require caller capability checks.

## Sequential measurements

CPU0, 640x480/1000 deterministic points, seed 987654321, placement 128, two warmups, **3 fresh alternating processes x 50 passes** in CONTROL/SCRATCH/REVERSE/BOTH order. Units ms/pass median [min,max]. `S/N/R/X` are independent oracle searched/no-minimum/reverse/reverse-rejected per pass, not production counters; every benchmark asserts full oracle equality. Checksums/valid counts are identical across the four variants. Code `00/10/01/11` means scratch/reverse option bits.

| mode ws/range backend | 00 | 10 | 01 | 11 | checksum / valid | S/N/R/X |
|---|---:|---:|---:|---:|---:|---:|
| matcher 15/120 AVX2 | .90771 [.90501,.91332] | .91705 [.91527,.92676] | .74659 [.74384,.74672] | .73629 [.73593,.73762] | 1912050 / 605 | 1000/0/542/395 |
| matcher 15/128 AVX2 | .89238 [.89152,.90185] | .90456 [.90019,.90726] | .72283 [.71915,.72348] | .71098 [.71093,.71222] | 2082550 / 607 | 1000/0/543/393 |
| sub-pre 15/120 AVX2 | .99265 [.99052,.99740] | 1.00141 [.99925,1.00358] | .83442 [.83436,.84397] | .81393 [.81192,.81724] | 2197050 / 586 | 1000/0/584/414 |
| sub-pre 31/128 AVX2 | 1.67745 [1.67559,1.70525] | 1.69547 [1.69444,1.69562] | 1.56697 [1.55945,1.57860] | 1.55418 [1.54840,1.56835] | 1891200 / 735 | 1000/0/445/265 |
| matcher 7/24 AVX2 | .17060 [.16733,.17104] | .17081 [.16876,.17084] | .11434 [.11407,.11986] | .11379 [.11361,.11395] | 1210800 / 644 | 1000/0/591/356 |
| matcher 15/120 AVX512 | .74244 [.73909,.74701] | .75075 [.74977,.75442] | .57348 [.57252,.57558] | .56537 [.56475,.56616] | 1912050 / 605 | 1000/0/542/395 |
| matcher 15/128 AVX512 | .70585 [.70474,.71008] | .71585 [.70944,.71590] | .53875 [.53579,.54399] | .52594 [.52295,.69028] | 2082550 / 607 | 1000/0/543/393 |
| sub-pre 15/120 AVX512 | .80568 [.80155,.98224] | .82051 [.82046,.82127] | .65480 [.64647,.65658] | .63857 [.62580,.63949] | 2197050 / 586 | 1000/0/584/414 |
| sub-pre 31/128 AVX512 | .91687 [.91147,.92168] | .92298 [.92212,.92544] | .79399 [.79209,.79692] | .76758 [.76485,.77129] | 1891200 / 735 | 1000/0/445/265 |
| matcher 7/24 AVX512 | .15437 [.15330,.15955] | .15569 [.15340,.15587] | .10186 [.10172,.10376] | .10121 [.09856,.10194] | 1210800 / 644 | 1000/0/591/356 |

Reversed-order **5 x 60** at 15/120 AVX512: 00 .73866 [.73599,.75245], 10 .74978 [.74727,.75361], 01 .57381 [.57206,.59385], 11 .56627 [.56451,.56691]. AVX2: 00 .90449 [.90276,1.40242], 10 .91835 [.91711,.91995], 01 .74507 [.74223,.75063], 11 .73622 [.73386,1.09293]. These spreads overlap in several comparisons; a difference within spread is not claimed. Reverse alone provides a substantial repeatable representative benefit; enable **REVERSE ON**. SCRATCH alone has small regressions or overlapping results, while combined sometimes improves versus reverse alone (not consistently separated, including repeats and TBB below). Conservatively keep **SCRATCH OFF** as an independent default; retain the option for future evaluation. No frequency/cache cause asserted.

## TBB comparison

TBB CONTROL, REVERSE and BOTH, `SSBM_BENCH_THREADS=4|8` sets `tbb::global_control` concurrency cap, `taskset -c 0-7` for every process; cap is **not** an observed active-worker count. Three fresh alternating processes x 50 passes per cell, matcher-sub-pre AVX512, placement 128; median [min,max] ms/pass. Checksums/valid/oracle counts identical across variants. No sequential-vs-TBB scaling claim.

| ws/range cap | CONTROL | REVERSE | BOTH | checksum / valid | S/N/R/X |
|---|---:|---:|---:|---:|---:|
| 15/120 4 | .26809 [.26242,.26810] | .22140 [.22063,.22743] | .21377 [.21183,.21462] | 2197050 / 586 | 1000/0/584/414 |
| 15/120 8 | .18680 [.17720,.18829] | .15926 [.15696,.16596] | .16608 [.15462,.17412] | 2197050 / 586 | 1000/0/584/414 |
| 31/128 4 | .28998 [.28756,.29254] | .25932 [.25340,.25984] | .25197 [.24832,.25255] | 1891200 / 735 | 1000/0/445/265 |
| 31/128 8 | .19420 [.18937,.20617] | .17358 [.17226,.18745] | .17266 [.16781,.17314] | 1891200 / 735 | 1000/0/445/265 |

## Previous control and profiling

Preserved `build_0007_final_seq` executable and its own library (confirmed by `ldd`; not rebuilt), validated at `82d3694b2ec3ec3e6826209eeca9812499454007`, compared with new CONTROL using identical placement/options, three alternating fresh processes x 50. Representative old → new ms/pass: matcher 15/120 AVX2 1.41964 [1.41142,1.44419] → 1.40266 [1.40151,1.40487]; matcher-sub-pre 31/128 AVX512 1.20925 [1.20248,1.21708] → 1.24530 [1.22425,1.27526]. Reversed-order **5 x 50** for the latter: old .91055 [.90456,.91397], new .91697 [.91155,.92538] (overlap); matcher 31/128 AVX2 old 1.56309 [1.55999,1.64818], new 1.57221 [1.56462,1.59030] (overlap). Outputs/checksums and oracle counts match. Marked timing regimes differed between sets; no material cross-revision regression established in repeats and no causal claim. Full comparison log remains local.

Attempted unprivileged `perf stat -e cycles,instructions` on selected sequential process; access denied (`perf_event_paranoid=4`, no permitted events). No privileged settings changed; no samples or component time percentages are available. Independent oracle reports reverse checks for 542/1000 raw 15/120 and 584/1000 filtered-sub 15/120 points, and the reverse-only timing comparison identifies meaningful reverse-decision overhead in this workload; it does not quantify residual SAD/minima/subpixel shares. Further F prioritization needs an authorized profile or equivalent evidence.

No full helper guard matrix rerun, cap-1 sweep, TBB race sanitizer, physically unsupported CPU, or sampled profile. No GitHub Actions, machine setting changes or agent-started background process. Hardware test/benchmark execution stayed below 30 minutes.
