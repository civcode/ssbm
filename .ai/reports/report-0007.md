# Report 0007 — bounded SAD on internally filtered images

**Tier 2: completed.** Input `4c9d6f2fe47ba8448ff42bb53edffd18f1447a95`; validated source `82d3694b2ec3ec3e6826209eeca9812499454007` (README-only change after measurement). Known-good is limited to the configurations and tests below. Both bounded options remain OFF by default; no semantics or golden changes. Checkout `~/workspace/ssbm`; local ignored evidence `out/handoff-0007/` verified with `git check-ignore`. Previous archives and unrelated `.env` preserved.

AMD Ryzen 9 9950X, 16 cores/32 logical CPUs; Linux x86-64 7.0.0-44-generic; GCC 13.3.0, OpenCV 4.6.0, TBB 2021.11.0. Affinity allowed 0-31; sequential measurements pinned CPU 0, one application thread. Release `-O3 -DNDEBUG -std=gnu++17`; per-source AVX2 `-mavx2` and AVX512 `-mavx2 -mavx512f -mavx512bw -mavx512vl`. Both capabilities confirmed before direct ISA calls. Other selected defaults remained FULL, exact AVX2 ON, eight-only sliding AVX2 OFF, AVX512 sliding/wide ON, AVX512 fixed OFF, subpixel SSE2/AVX2 REGISTER and AVX512 PAIR, Sobel PACK/NARROW. No host settings changed.

## Validation and provenance

Sequential Release CONTROL=(filtered AVX2 0, AVX512 0), BOUND2=(1,0), BOUND512=(0,1) each built and passed **11/11 CTest** and **8/8** independent corrected golden comparisons, zero failures/skips. Printed ISA and option IDs confirmed. Candidate tests compare bounded costs with independent scalar oracle for ws15/17/21/31/33, 1/7/8/15/16/24/31/32/64/120/128/136 counts, reverse geometry and row edges, random 0..62, flat and 0 vs 62 maximum (31²×62=59582); separate generic regression exercises 0..255 maximum contrast exceeding u16. Independent end-to-end raw and prefiltered oracle covers both subpixel modes. Selector pointer checks cover trusted vs raw and ws15/17/31/33; because native dispatch prefers AVX512, BOUND2 was additionally run with `SSBM_FORCE_AVX512=0` to exercise its actual AVX2 selector. Raw public/direct entry points remain generic. Actual ftzero=31 Sobel output is checked against a per-pixel oracle; matcher checks use independently prefiltered images.

Both options ON TBB build and both ON with AVX512 FIXED512 ON each passed **11/11 CTest** and **8/8** independent golden comparisons. The FIXED512 fallback benchmark explicitly printed `bounded_sad_selected=0`; forced AVX2 TBB regression also passed. TBB selector checks with both options ON printed zero for raw matcher at ws15/31/33 and filtered ws15/33, one for filtered ws31, on both backends; entry selection does not count subsequent edge/tail fallback.

Fresh selected default sequential, SSE-only, AVX2-only and TBB builds each passed **11/11 CTest** and **8/8** independent golden comparisons. Debug ASan+UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`) targeted `simd_baseline|edge|sad31|sad17|flush_repro`: BOUND2, BOUND512 and final CONTROL defaults each **7/7**, zero failed/skipped. Standalone process-local guard-page `tests/sad_bounded_guard.cpp` passed **512 bounded+generic cases** with `-O3 -UNDEBUG -mavx2 -mavx512f -mavx512bw -mavx512vl` and again with `-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer -no-pie`. Guard coverage is the AVX512 raw helper, not full library ROI or bounded AVX2; ASan does not establish logical ROI padding safety inside a parent allocation.

## Isolated filtered SAD

All timings fixed seed 987654321, 640x480/1000 points, placement range 128, two warmups, pinned CPU0, **3 fresh alternating processes x 80 passes**; ms/pass median [min,max]. `sad-pre` prefilters outside timing. CONTROL vs respective BOUND, checksum for 80 passes; low-level valid=0. Actual `bounded_sad_selected` was 1 for candidate ws17/21/31 and 0 for controls/ws15/33; entries may still fall back at boundaries/partials.

| ws/range | AVX2 CONTROL | AVX2 BOUND | AVX512 CONTROL | AVX512 BOUND | checksum |
|---|---:|---:|---:|---:|---:|
| 15/128 | .20192 [.20153,.20259] | .20248 [.20168,.20252] | .08144 [.08104,.08162] | .08102 [.08070,.08142] | 1110729520 |
| 17/120 | .27065 [.27011,.27655] | .26471 [.26447,.26990] | .15855 [.15846,.15859] | .15140 [.15100,.15268] | 1432069840 |
| 17/128 | .24018 [.24010,.24052] | .23422 [.23365,.23437] | .09413 [.09360,.09565] | .08861 [.08839,.08920] | 1426329680 |
| 21/120 | .38323 [.38291,.38346] | .38251 [.37773,.38252] | .20134 [.20107,.20199] | .20597 [.20326,.28948] | 2183013920 |
| 21/128 | .33799 [.33782,.33926] | .33305 [.33176,.33402] | .12028 [.11728,.12121] | .11185 [.11145,.11357] | 2175606400 |
| 31/64 | .37483 [.37450,.38308] | .36799 [.36772,.37138] | .13884 [.13686,.14579] | .12839 [.12817,.12854] | 4756054720 |
| 31/112 | .71974 [.71648,.72021] | .70729 [.70689,.70927] | .31950 [.31423,.32366] | .34419 [.34389,.34590] | 4738729680 |
| 31/120 | .82724 [.82711,.83133] | .82046 [.82015,.83599] | .40133 [.40020,.40390] | .42810 [.42624,.42940] | 4754059680 |
| 31/128 | .74744 [.74691,.74965] | .73507 [.73449,.73813] | .21667 [.21478,.21994] | .20708 [.20458,.21049] | 4738872480 |
| 33/128 | .80150 [.80002,.80219] | .80068 [.79797,.80225] | .23737 [.23257,.23807] | .23757 [.23689,.23987] | 5370682160 |

Reversed-order **5 x 80**: AVX2 17/128 control .23976 [.23845,.24287], bound .23340 [.23216,.23457]; 31/128 .74716 [.74519,.74811] vs .73445 [.73349,.73519]; 31/120 .82735 [.82617,.94035] vs .82543 [.81995,.86452] (overlap). AVX512 31/112 control .31649 [.31437,.32145] vs bound .34203 [.34054,.34289]; 31/120 .40042 [.39726,.40141] vs .42752 [.42602,.43089]; 21/120 .20037 [.20011,.20069] vs .20177 [.20105,.20443]. Same checksums as table. These demonstrate 31 tail-heavy AVX512 regressions, despite gains at some aligned sizes.

## End-to-end filtered matcher

Three fresh alternating processes x 40 passes, placement 128. Full matcher includes prefilter. Checksum/valid identical between candidates and control. `S/N/R/X` are independent oracle searched/no-minimum/reverse/reverse-rejected per pass; benchmark asserts full result equality, not just checksum.

| mode ws/range | backend | CONTROL | BOUND | checksum / valid | S/N/R/X |
|---|---|---:|---:|---:|---:|
| pre 17/120 | AVX2 | 1.00904 [1.00825,1.01372] | 1.00508 [1.00290,1.01433] | 1931480 / 627 | 1000/0/566/373 |
| sub-pre 17/120 | AVX2 | 1.04428 [1.04415,1.04477] | 1.03264 [1.02985,1.03712] | 1932040 / 627 | 1000/0/566/373 |
| pre 17/128 | AVX2 | .99159 [.98379,.99431] | .98765 [.98562,.99172] | 2079200 / 628 | 1000/0/568/372 |
| sub-pre 17/128 | AVX2 | 1.03475 [1.02496,1.10069] | 1.02008 [1.01578,1.04300] | 2079840 / 628 | 1000/0/568/372 |
| pre 31/120 | AVX2 | 1.73645 [1.73081,1.76716] | 1.73098 [1.72071,1.73857] | 1400760 / 731 | 1000/0/444/269 |
| sub-pre 31/120 | AVX2 | 1.76317 [1.76255,1.76520] | 1.76136 [1.75814,1.78517] | 1400480 / 731 | 1000/0/444/269 |
| pre 31/128 | AVX2 | 1.65412 [1.64526,1.65624] | 1.63709 [1.63335,1.63726] | 1513240 / 735 | 1000/0/445/265 |
| sub-pre 31/128 | AVX2 | 1.67344 [1.66784,1.69129] | 1.66962 [1.66304,1.76071] | 1512960 / 735 | 1000/0/445/265 |
| pre 17/120 | AVX512 | .81647 [.81590,.83438] | .81106 [.80936,.81295] | 1931480 / 627 | 1000/0/566/373 |
| sub-pre 17/120 | AVX512 | .84551 [.84423,.85140] | .83653 [.83591,.84650] | 1932040 / 627 | 1000/0/566/373 |
| pre 17/128 | AVX512 | .75419 [.75413,.75536] | .75170 [.74906,.75785] | 2079200 / 628 | 1000/0/568/372 |
| sub-pre 17/128 | AVX512 | .78025 [.77291,.78146] | .78368 [.77989,.78626] | 2079840 / 628 | 1000/0/568/372 |
| pre 31/120 | AVX512 | 1.12086 [1.12021,1.45318] | 1.14826 [1.14726,1.15339] | 1400760 / 731 | 1000/0/444/269 |
| sub-pre 31/120 | AVX512 | 1.13732 [1.13666,1.14462] | 1.16790 [1.16766,1.17075] | 1400480 / 731 | 1000/0/444/269 |
| pre 31/128 | AVX512 | .88449 [.87916,.88796] | .88194 [.87410,1.02873] | 1513240 / 735 | 1000/0/445/265 |
| sub-pre 31/128 | AVX512 | .91230 [.90180,.91666] | .89931 [.89273,.90082] | 1512960 / 735 | 1000/0/445/265 |

Reversed-order 5 x 50 sub-pre 31/128 AVX2 control 1.67863 [1.66924,1.70850] vs bound 1.66243 [1.65996,1.71196], checksum 1891200/735; 31/120 AVX2 1.76600 [1.75874,1.89116] vs 1.76161 [1.74922,1.77103], checksum 1750600/731. Both overlap, so no measurable difference is claimed. AVX512 31/120 control 1.14004 [1.13745,1.16964] vs bound 1.17408 [1.16877,1.19029] also narrowly overlaps; initial sample did not. AVX2 kernel gains are small (roughly 1–3% in favorable cases), with little consistent whole-pipeline separation, so conservatively leave **AVX2 OFF** pending a meaningful representative pipeline benefit. Leave **AVX512 OFF** due to repeated 31/112 and 31/120 kernel regressions. This is not a claim that every input regresses.

## Shared matcher refactor comparison

Preserved handoff-0006 `build_0006_final_seq/simd_baseline` was not rebuilt; `ldd` confirmed its own old shared library, built at known-good `5290c2f53963efd1b14b48afbfa147b2880a38bb`. Compared with new CONTROL on identical placement/seed/options in three alternating processes x 40 passes. These are elapsed-time comparisons across revisions, not proof of cause. All output checksums, valid counts and oracle decisions matched; complete raw log in archive. Representative ms/pass old [min,max] → new [min,max]:

| mode ws/range | AVX2 old → new | AVX512 old → new | checksum / valid | S/N/R/X |
|---|---|---|---:|---:|
| matcher 15/120 | .93297 [.92723,.94705] → .89819 [.89701,.89908] | .76665 [.75439,.77549] → .73148 [.73040,.73188] | 1529640 / 605 | 1000/0/542/395 |
| pre 15/120 | .98869 [.98098,.99211] → .95974 [.95567,.95990] | .79665 [.79426,.81341] → .78304 [.77476,.78719] | 1756880 / 586 | 1000/0/584/414 |
| sub-pre 15/120 | 1.01332 [1.00891,1.02101] → .99090 [.98881,.99242] | .83838 [.82490,.84238] → .81171 [.80314,.81425] | 1757640 / 586 | 1000/0/584/414 |
| matcher 31/128 | 1.58624 [1.58454,1.59737] → 1.55933 [1.55310,1.58655] | .86030 [.85082,.86807] → .83560 [.82747,.83737] | 1271760 / 794 | 1000/0/395/206 |
| pre 31/128 | 1.68448 [1.66862,1.68830] → 1.63881 [1.63594,1.64404] | .92687 [.91973,.92888] → .88906 [.88684,.89271] | 1513240 / 735 | 1000/0/445/265 |
| sub-pre 31/128 | 1.73165 [1.71236,1.87619] → 1.68307 [1.67812,1.70860] | .95956 [.92805,1.05134] → .90689 [.90632,1.14651] | 1512960 / 735 | 1000/0/445/265 |

No material sequential refactor regression detected in this subset. TBB correctness was independently checked, but a controlled worker-count TBB performance comparison was not made; no claim about TBB performance.

## Assembly and scope

Object disassembly archived. AVX2 bounded uses existing SAD tile machinery with runtime row-loop/chunk choice; AVX512 source instantiates compile-time single-chunk tiles. Candidate objects contain `vmpsadbw` or `vdbpsadbw` and widening `vpmovzxwd`; symbolized AVX512 single-chunk 128-wide instantiations are present. No claim that all widening disappears: final u16→u32 output remains required. AVX2 object `.text` control 35,068 vs BOUND2 41,201 bytes; AVX512 control 27,428 vs BOUND512 36,337 bytes. Exact hot-loop spill attribution was not established; no speculative cache/frequency cause for timings.

Old all-count guard harness and separate bounded AVX2 guard page omitted; earlier handoff guard evidence remains. No full sweep, no privileged changes, GUI, F overhead redesign or GitHub Actions. Test/benchmark execution was below 30 minutes; no safety stop signal or agent-started background process.
