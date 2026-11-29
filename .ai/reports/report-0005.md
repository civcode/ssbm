# Report 0005 — exact SAD partials and wide tile

**Tier 2: completed.** Input `5740d8adaf060b1cb2053e17261edfebec29bc2b`; validated final source `24a016a181f10a8718439df0ac598a657b9ce185`. Known-good is limited to the stated tests, machine and configurations. No semantics or golden files changed. Checkout `~/workspace/ssbm`; ignored evidence `out/handoff-0005/` verified by `git check-ignore`. Prior archives and unrelated `.env` untouched.

Ryzen 9 9950X, Linux x86-64 7.0.0-44-generic, GCC 13.3.0, OpenCV 4.6.0, TBB 2021.11.0; affinity available 0-31; all timings pinned CPU 0, sequential, one application thread. Release `-O3 -DNDEBUG -std=gnu++17`; AVX2 TU `-mavx2`, AVX512 TU `-mavx512f -mavx512bw -mavx512vl -mavx2`. FULL SAD, SSE2/AVX2 subpixel REGISTER, AVX512 subpixel PAIR, Sobel PACK/NARROW remained unchanged. Native detector and direct regression confirmed AVX2 and AVX512 before ISA-specific tests. No machine settings changed.

## Validation

Sequential AVX2+AVX512 ON Release configurations CONTROL=(sliding AVX2 0, AVX512 0, wide 0), SLIDING=(1,1,0), WIDE=(1,1,1) each built and passed CTest **11/11**, zero failures/skips. Printed IDs and scalar/SSE2/AVX2/AVX512 execution verified. Expanded independent SAD regression covers counts 1..15 alone and after 16-prefix, reverse-style feature geometry, row edges, windows 1/3/15/17/31/33/257 and ranges 128/136/144 (255/257 windows use range 16 in this integration test). Full matcher and corrected scalar oracles remain active.

Selected fresh defaults `(0,1,1)` were built sequential, SSE-only (both AVX OFF), AVX2-only, and TBB both ON. Each passed **11/11** CTest; independent corrected golden script passed **8/8** per configuration, 32/32 overall. No golden updates. Debug ASan+UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`) targeted `simd_baseline|edge|sad31|sad17|flush_repro`: SLIDING, WIDE and selected defaults each **7/7**, 0 failed/skipped.

Standalone `tests/sad_sliding_guard.cpp`, process-local mmap/mprotect immediately after each row, compiled with the requested AVX512/AVX2 flags only after capability confirmation: optimized **3360 partial + 84 wide** cases passed; ASan/UBSan (`-O1 -g -no-pie`) **3360 + 84** passed; AVX2-only `-O3 -mavx2` **210 partial** passed. These guard tests cover raw helpers, not all full-library paths. ASan alone cannot prove logical ROI padding safety.

## Same-revision measurements

All use fixed seed 987654321, 640x480/1000 points, two warmups, fresh alternating processes, `taskset -c 0`. Values ms/pass median [min,max], not historical comparisons. Low-level valid=0. Range placement is explicit so points are identical across compared ranges. Printed option IDs and checksums are in the raw logs. For partials CONTROL vs SLIDING, **3 runs x 100 passes**, placement 128; checksums match each pair and both backends:

| ws/range | backend | CONTROL | SLIDING | checksum |
|---|---|---:|---:|---:|
| 15/7 | AVX2 | 2.00534 [1.98771,2.47642] | 1.99304 [1.98680,2.01301] | 3844574200 |
| 15/7 | AVX512 | 1.99181 [1.97092,2.00868] | .07030 [.05060,.07085] | 3844574200 |
| 15/8 | AVX2 | .21446 [.20546,.22139] | .08411 [.07423,.08427] | 3841205500 |
| 15/8 | AVX512 | .25484 [.24850,.26799] | .06039 [.05017,.08018] | 3841205500 |
| 15/15 | AVX2 | 2.09466 [2.05476,2.15053] | 2.20929 [2.18244,2.21864] | 3835646800 |
| 15/15 | AVX512 | 2.20722 [2.17551,2.22923] | .10244 [.10235,.14250] | 3835646800 |
| 15/24 | AVX2 | .30484 [.28741,.34393] | .18732 [.17736,.21717] | 3834476300 |
| 15/24 | AVX512 | .32644 [.32217,.33629] | .14121 [.11130,.18117] | 3834476300 |
| 15/112 | AVX2 | .43956 [.40946,.44895] | .44963 [.40966,.44989] | 3841544200 |
| 15/112 | AVX512 | .25199 [.21208,.27227] | .24471 [.22377,.26306] | 3841544200 |
| 15/120 | AVX2 | .63750 [.61774,.68229] | .50092 [.49273,.50554] | 3844656400 |
| 15/120 | AVX512 | .48646 [.47236,.53352] | .26968 [.26310,.32941] | 3844656400 |
| 15/128 | AVX2 | .41408 [.40432,.42369] | .43385 [.41276,.43395] | 3834787000 |
| 15/128 | AVX512 | .17163 [.14356,.18068] | .16997 [.09120,.18005] | 3834787000 |
| 31/120 | AVX2 | 2.21032 [2.17700,2.24275] | 1.62118 [1.33951,1.62871] | 16409725400 |
| 31/120 | AVX512 | 1.69024 [1.68018,1.72132] | .81843 [.81822,.85191] | 16409725400 |

Timings shifted substantially between regimes; do not attribute the shifts to a specific cause. Repeated AVX2 cases 5 x 50 passes: range 15 CONTROL 1.03879 [1.03001,1.05760], SLIDING 1.08799 [1.08401,1.09446]; reversed process order confirmed CONTROL 1.03459 [1.03258,1.04460], SLIDING 1.10245 [1.08550,1.71249]. Both use the old arbitrary-tail helper, but the enabled build is measurably slower here; code-layout/compiler effects are possible, not established. In that reverse-order repeat range 8 CONTROL .10516 [.09964,.10600], SLIDING .03415 [.03389,.03782]; range 120 CONTROL .30207 [.29908,.30333], SLIDING .23216 [.23137,.23251]. Range 7 and 112/128 spreads overlap in the repeat. We conservatively leave **AVX2 sliding OFF** despite its substantial common-eight-tail gains, because of the reproducible range-15 regression. This leaves a significant AVX2 arbitrary-tail bottleneck for later work; no redesign here.

Wide comparison SLIDING vs WIDE AVX512, **5 fresh alternating runs x 80 passes**, common placement 256, checksums identical; repeat chosen after noisy initial 3 x 100 (also archived):

| ws/range | SLIDING | WIDE | checksum |
|---|---:|---:|---:|
| 15/128 | .09112 [.09064,.56441] | .08162 [.08139,.08326] | 3072838640 |
| 15/136 | .11970 [.11920,.12095] | .10887 [.10843,.10984] | 3070475040 |
| 15/256 | .16916 [.16832,.16973] | .14895 [.14793,.14981] | 3068444800 |
| 31/128 | .26620 [.26409,.26783] | .22232 [.21986,.22371] | 13110278720 |
| 17/128 | .10733 [.10679,.10991] | .09524 [.09503,.09634] | 3948292320 |

The initial 15/256 wide spreads overlapped, so only the repeat supports that comparison. Wide candidate improves tested 128+ cases without a measured regression; enable **WIDE512 ON**. AVX512 sliding improves 7/8/15/24/120 and ws31/120, while 112/128 controls overlap; enable **AVX512 sliding ON**. All experimental controls remain available. The comparison across 112/120/128 at identical placement shows a discontinuity remains, but same-range comparisons above are needed to distinguish candidate effect.

## Whole matcher selected defaults vs CONTROL

Three fresh alternating processes x 50 passes, ws15, placement 128. Selected `(0,1,1)` vs `(0,0,0)`; oracle verifies every output. Counts `S/N/R/X` are independent oracle searched/no-minimum/reverse/reverse-rejected per pass, not production instrumentation. Checksums/valid and counts match controls.

| mode/range | backend | CONTROL | selected | checksum / valid | S/N/R/X |
|---|---|---:|---:|---:|---:|
| matcher/120 | AVX512 | .93313 [.92702,.93978] | .77957 [.77895,.78224] | 1912050 / 605 | 1000/0/542/395 |
| matcher-sub/120 | AVX512 | .97114 [.95576,1.00605] | .79793 [.79595,1.12439] | 1911650 / 605 | 1000/0/542/395 |
| matcher-pre/120 | AVX512 | .99722 [.97489,1.00438] | .82206 [.79521,.86055] | 2196100 / 586 | 1000/0/584/414 |
| matcher/128 | AVX512 | .73597 [.73461,.75741] | .72997 [.72703,.73997] | 2082550 / 607 | 1000/0/543/393 |
| matcher-sub/128 | AVX512 | .77285 [.76373,.77435] | .76189 [.75942,.76702] | 2081300 / 607 | 1000/0/543/393 |
| matcher-pre/128 | AVX512 | .79156 [.79122,.79418] | .77247 [.76853,.77562] | 2524700 / 594 | 1000/0/586/406 |
| matcher/120 | AVX2 | 2.08557 [2.08216,2.16001] | 2.14997 [2.12933,2.25170] | 1912050 / 605 | 1000/0/542/395 |
| matcher-sub/120 | AVX2 | 2.23419 [2.16825,2.23949] | 2.17640 [2.16648,2.23942] | 1911650 / 605 | 1000/0/542/395 |
| matcher-pre/120 | AVX2 | 2.21533 [2.20183,2.23936] | 2.26805 [2.19797,2.26979] | 2196100 / 586 | 1000/0/584/414 |

Overlapping spreads do not establish a difference. AVX512 matcher-sub/120 and matcher/128 overlap despite lower selected medians. AVX2 selected uses the same disabled sliding option as CONTROL; its observed spreads overlap. Initial all-on WIDE vs CONTROL also measured matcher-sub-pre and AVX2 120, with gains in those particular runs; see archived `bench-matcher-summary.txt`. The selected default deliberately does not claim those AVX2 gains.

## Assembly and scope

Archived Release object disassembly shows AVX2 `vmpsadbw` (VPMPSADBW) in the enabled build, AVX512 `vdbpsadbw`, masked `vmovdqu8` loads and masked `vmovdqu32` stores, and widening `vpmovzxwd`. Inspected wide-loop sequence broadcasts a feature dword and uses it for multiple SAD instructions, with register `vpaddw`; vector stack references also exist in the wider function. No blanket no-spill or throughput claim. No independent guarantee for every compiler/CPU, full sweep, pipeline redesign or GUI visualization. No privileged changes or GitHub Actions; no agent-started background process remains. Test/benchmark execution was below 30 minutes.
