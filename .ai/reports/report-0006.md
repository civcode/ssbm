# Report 0006 — all-count AVX2 partials and fixed AVX512 windows

**Tier 2: completed.** Input `9a4423a5d8dba0423e09be0265b32be017e3bbb4`; validated source `5290c2f53963efd1b14b48afbfa147b2880a38bb`. Known-good is limited to these checks/configurations and machine. No golden or matching semantics changes. Checkout `~/workspace/ssbm`; logs, guard executables, disassembly and measurements under ignored `out/handoff-0006/` (verified). Prior archives and unrelated `.env` preserved.

Ryzen 9 9950X, 16 cores/32 logical CPUs, Linux x86-64 7.0.0-44-generic, GCC 13.3.0, OpenCV 4.6.0, TBB 2021.11.0; affinity allowed 0-31, timings on CPU 0, sequential one application thread. Release GCC `-O3 -DNDEBUG -std=gnu++17`; AVX2 source `-mavx2`, AVX512 source `-mavx512f -mavx512bw -mavx512vl -mavx2`. Capability checks and direct regression confirmed AVX2 and AVX512 before running ISA-specific harnesses. No host settings changed.

## Validation

Sequential Release CONTROL=(EXACT_AVX2 0, FIXED512 0), EXACT=(1,0), FIXED=(0,1), both ISAs ON, each passed **11/11 CTest** and **8/8** independent corrected golden comparisons, zero failures/skips. Output confirmed actual scalar/SSE2/AVX2/AVX512 and option IDs. All retained E1 controls stayed as selected: FULL SAD, AVX2 eight-only sliding OFF, AVX512 sliding ON, wide ON, subpixel SSE2/AVX2 REGISTER and AVX512 PAIR, Sobel PACK/NARROW.

Selected default `(1,0)` fresh sequential, SSE-only, AVX2-only and TBB builds each passed **11/11 CTest** and **8/8** independent golden comparisons (44/44 and 32/32 respectively). Targeted Debug ASan/UBSan `simd_baseline|edge|sad31|sad17|flush_repro`, `-fsanitize=address,undefined -fno-omit-frame-pointer`, both ISAs ON: EXACT, FIXED and final selected each **7/7**, zero failed/skipped.

Standalone `tests/sad_sliding_guard.cpp` after capability confirmation: optimized `-O3 -UNDEBUG -mavx2 -mavx512f -mavx512bw -mavx512vl` and ASan/UBSan `-O1 -g -no-pie` each passed **6300 partial + 84 wide + 36 fixed narrow** cases; AVX2-only `-O3 -mavx2` passed **3150** partial cases. Process-local guard pages cover raw helper logical row boundaries, not every full-library ROI path. Integration tests independently compare scalar oracles, arbitrary 1..15 counts and prefixes, edge and reverse geometry, and corrected matching semantics. ASan does not prove absence of all logical ROI reads inside a parent allocation.

## Kernel measurements

Fresh alternating processes, pinned CPU 0, 640x480/1000 deterministic points, seed 987654321, two warmups, **3 runs x 80 passes**, FULL/wide ON, ms/pass median [min,max]. AVX2 CONTROL vs EXACT, placement 128; checksums identical, valid=0:

| ws/range | CONTROL | EXACT | checksum |
|---|---:|---:|---:|
| 15/7 | 1.04571 [.99484,1.29238] | .08908 [.08904,.11672] | 3075659360 |
| 15/8 | .10026 [.09992,.10474] | .03587 [.03586,.03597] | 3072964400 |
| 15/15 | 1.03468 [1.03368,1.04525] | .06284 [.06255,.06303] | 3068517440 |
| 15/24 | .14451 [.14320,.14701] | .07842 [.07816,.07961] | 3067581040 |
| 15/31 | 1.07217 [1.07144,1.07316] | .10602 [.10591,.10701] | 3070614480 |
| 15/112 | .19876 [.19853,.19928] | .19888 [.19857,.19939] | 3073235360 |
| 15/120 | .29659 [.29639,.30138] | .23781 [.23248,.23811] | 3075725120 |
| 15/128 | .20366 [.20366,.20392] | .20445 [.20400,.20483] | 3067829600 |
| 31/120 | 1.10443 [1.10049,1.10792] | .82534 [.82526,1.37935] | 13127780320 |

Reversed-order repeat **5 x 80**: 15/112 CONTROL .19850 [.19759,.23361], EXACT .19784 [.19687,.25542]; 15/128 CONTROL .20316 [.20307,.20347], EXACT .20351 [.20338,.20462] (overlapping spreads, no measurable difference); 15/15 CONTROL 1.03390 [1.03082,1.05352], EXACT .06304 [.06267,.06349]; 15/120 CONTROL .29744 [.29536,.30188], EXACT .23635 [.23188,.23815]. EXACT addresses the previously problematic arbitrary 15-tail as well as 8-tail; unlike the rejected eight-only control, no meaningful representative regression was established. The 31/120 initial spreads overlap due to an outlier, so no gain is claimed there from that sample.

AVX512 CONTROL vs FIXED, placement 256 for all, 3 x 80; all pair checksums identical and valid=0. Covers 16/32/64/128 tile widths and 256, fixed and generic window cases:

| ws/range | CONTROL | FIXED | checksum |
|---|---:|---:|---:|
| 15/16 | .03457 [.03442,.05021] | .03287 [.03262,.03414] | 3071542320 |
| 15/32 | .03799 [.03760,.03824] | .03564 [.03548,.03583] | 3070638160 |
| 15/64 | .05148 [.05115,.06460] | .05071 [.05058,.05251] | 3075802240 |
| 15/120 | .12968 [.12927,.13045] | .12476 [.12414,.12502] | 3072442240 |
| 15/128 | .08231 [.08219,.08298] | .08225 [.08122,.08368] | 3072838640 |
| 15/256 | .14763 [.14718,.14791] | .14614 [.14600,.14674] | 3068444800 |
| 17/128 | .09421 [.09410,.09457] | .09463 [.09456,.09484] | 3948292320 |
| 21/128 | .11740 [.11703,.11746] | .13065 [.13055,.13097] | 6022297920 |
| 31/128 | .21764 [.21725,.21971] | .30158 [.30051,.30757] | 13110278720 |
| 25/128 | .15639 [.15578,.15932] | .15854 [.15751,.16142] | 8529589200 |

Reversed-order **5 x 80** confirmed fixed 21/128 .13086 [.12860,.13334] vs control .11675 [.11520,.11818], and fixed 31/128 .30150 [.30078,.30173] vs .21782 [.21730,.21916]. Unspecialized 25/128 fixed-build .15842 [.15757,.15874] vs control .15533 [.15394,.15653]; code-layout or other causes not established. Fixed 15/120 improved .12387 [.12366,.12504] vs .12924 [.12920,.12976], but 17/128 spreads overlap. Therefore leave **FIXED512 OFF** despite isolated gains. Enable **EXACT_AVX2 ON**; both controls remain selectable. No per-window dispatch redesign.

## Whole matcher

Three alternating fresh processes x 50 passes, placement 128, ws15, prefilter as named. Each candidate's output is asserted equal to the independent oracle. Counts `S/N/R/X` = oracle searched/no-minimum/reverse/reverse-rejected per pass, not production instrumentation. Checksums and valid counts agree between controls and candidate; ms/pass median [min,max].

| mode/range/backend | CONTROL | candidate | checksum / valid | S/N/R/X |
|---|---:|---:|---:|---:|
| matcher/120 AVX2 EXACT | 1.03657 [1.02730,1.18436] | .92402 [.92007,.92547] | 1912050 / 605 | 1000/0/542/395 |
| matcher-pre/120 AVX2 EXACT | 1.08671 [1.08648,1.09971] | .98539 [.97279,.98982] | 2196100 / 586 | 1000/0/584/414 |
| matcher-sub-pre/120 AVX2 EXACT | 1.12125 [1.10678,1.77757] | 1.01842 [1.00962,1.01990] | 2197050 / 586 | 1000/0/584/414 |
| matcher/128 AVX2 EXACT | .92600 [.92227,.92831] | .92162 [.91830,.92790] | 2082550 / 607 | 1000/0/543/393 |
| matcher-pre/128 AVX2 EXACT | .98389 [.98344,.98583] | .97096 [.96611,.97847] | 2524700 / 594 | 1000/0/586/406 |
| matcher-sub-pre/128 AVX2 EXACT | 1.01091 [1.00943,1.01554] | 1.00093 [.99381,1.01095] | 2525700 / 594 | 1000/0/586/406 |
| matcher/120 AVX512 FIXED | .75949 [.75383,.76380] | .75233 [.74725,.75433] | 1912050 / 605 | 1000/0/542/395 |
| matcher-pre/120 AVX512 FIXED | .81483 [.80118,.81803] | .80231 [.78861,.80314] | 2196100 / 586 | 1000/0/584/414 |
| matcher-sub-pre/120 AVX512 FIXED | .82586 [.82517,.83893] | .82959 [.80719,.83831] | 2197050 / 586 | 1000/0/584/414 |
| matcher/128 AVX512 FIXED | .72867 [.71815,.73247] | .72828 [.72536,.74583] | 2082550 / 607 | 1000/0/543/393 |
| matcher-pre/128 AVX512 FIXED | .77448 [.77033,.79597] | .78415 [.76885,.78693] | 2524700 / 594 | 1000/0/586/406 |
| matcher-sub-pre/128 AVX512 FIXED | .80243 [.79210,.80312] | .79969 [.79753,.80444] | 2525700 / 594 | 1000/0/586/406 |

Overlapping spreads are not measurable differences. The prefilter case measures the whole pipeline, not an isolated kernel. No border-rich synthetic matcher performance fixture was added; boundary correctness is covered separately.

## Assembly, size and limits

Archived `objdump`, `nm` and `size` outputs: AVX2 object `.text` CONTROL 19,060 vs EXACT 35,068 bytes; AVX512 object CONTROL 27,428 vs FIXED 37,429 bytes. Exact assembly contains `vmpsadbw`; fixed assembly has sequences of multiple `vdbpsadbw` with distinct offsets, consistent with unrolling. The fixed implementation uses compile-time window/chunk constants in source, but object still has `idiv` in generic/inlined paths; elimination of runtime division in every selected hot path was not established. ZMM stack stores and stack operands occur within the fixed SAD function, including `vpaddw` stack operands; not all were mapped to a particular measured window/hot loop. Thus no blanket no-spill or causal I-cache claim.

No wide-OFF additional performance matrix, full sweep, filtered-only dispatch, pipeline redesign or privileged changes. Hardware test/benchmark execution was below 30 minutes; no safety stop signal, GitHub Actions or agent-started background process.
