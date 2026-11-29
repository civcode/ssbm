# Report 0002 — AVX-512 SAD variants

**Tier 2; status: completed with archive limitation.** Tested source `cebd41f2f83eb56c746a544103d93fed05bf7927`; final source revision `2bea78d72ff75e1251de5ce638440ec66b44e045` differs only in the README description of the measured default. It is known-good for the stated checks on this workstation, not a general portability certification. No code or golden outputs were changed in this turn. FULL remains the default in CMake and the source fallback macro, and README now records the selection.

Checkout `~/workspace/ssbm`, branch master; AMD Ryzen 9 9950X, 16 cores/32 logical CPUs, Linux 7.0.0-44-generic x86-64, GCC 13.3.0, CMake 3.28.3, OpenCV 4.6.0, TBB 2021.11.0. Permitted affinity 0-31; timings pinned to CPU 0, sequential, one application thread. No host configuration changed. Unrelated untracked `.env` untouched.

A durable outside-checkout archive could not be created: both `~/.local/share/ssbm/agent-archive/0002` and `~/workspace/ssbm-agent-archive/0002` were denied by the read-only filesystem sandbox. Raw logs remain in `/tmp/ssbm-0002-*.log` and disassembly in `/tmp/ssbm-0002-disasm.txt`, outside Git but **ephemeral**; copy them to a user-provided durable archive before cleanup. No existing private data touched.

## Builds and validation

Separate `build_0002_legacy`, `build_0002_tails`, `build_0002_full` configured with `-DCMAKE_BUILD_TYPE=Release -DCMAKE_EXPORT_COMPILE_COMMANDS=ON -DUSE_TBB=OFF -DUSE_AVX2=ON -DUSE_AVX512=ON -DSSBM_AVX512_SAD_VARIANT=LEGACY|TAILS|FULL` respectively. GCC `-O3 -DNDEBUG`, C++17; ISA-specific source options as in CMake. Fresh processes reported actual AVX512 and variant IDs 0, 1, 2; regression printed scalar, SSE2, AVX2 and AVX512. All three built successfully and each passed CTest **11/11**, 0 failed/skipped. A fresh `build_0002_default` without a variant option resolved FULL and passed 11/11. Existing `build_handoff_sse` (both AVX ISAs OFF, TBB OFF) and `build_handoff_tbb` (both ON, TBB ON) rebuilt with FULL configured and each passed 11/11.

Debug `-fsanitize=address,undefined -fno-omit-frame-pointer` sequential, both AVX ISAs ON: FULL and TAILS each passed targeted `simd_baseline|edge|sad31|sad17|flush_repro` **7/7**, 0 failed/skipped. No golden differences. Independent oracle regression covers odd windows 1,3,5,7,9,15,17,21,31,33,255,257; ranges 16..144 in steps of 16 (255/257 only 16), random/equal/max-contrast patterns, contiguous/strided ROIs, output guards, final logical row, last logical pixel and exactly five spare bytes, plus subpixel and invalid-input checks. Thus boundary-fallback cases and five-spare fast cases agree with the oracle. ASan does not detect all logical ROI reads inside the parent allocation; no guard-page/poisoned-padding test was added. Existing direct-entry portability and legacy semantic limitations from report 0001 remain.

## Measurements

Each cell is ms/pass median [min,max] across **three fresh alternating processes**, 30 timed passes each after two warmups; 640x480, 1000 fixed deterministic points, seed 987654321. SAD order each round LEGACY, TAILS, FULL (AVX512), AVX2 (FULL build); command `taskset -c 0 ./build_0002_<variant>/simd_baseline --bench sad <avx512|avx2> <ws> <range> 30`. All four checksums matched for every row. For these measurements range argument is the exact low-level disparity count.

| ws/range | LEGACY AVX512 | TAILS AVX512 | FULL AVX512 | AVX2 | checksum |
|---|---:|---:|---:|---:|---:|
| 15/16 | .1212 [.1206,.1212] | .0513 [.0512,.0515] | .0452 [.0450,.0457] | .0590 [.0590,.0593] | 1152106830 |
| 15/32 | .2082 [.1813,.2403] | .0390 [.0374,.0474] | .0379 [.0363,.0470] | .0623 [.0614,.0769] | 1151852790 |
| 15/48 | .2693 [.2684,.2714] | .0629 [.0623,.0636] | .0617 [.0617,.0619] | .0995 [.0992,.1000] | 1149310620 |
| 15/64 | .0804 [.0801,.0806] | .0799 [.0796,.0810] | .0518 [.0518,.0520] | .1055 [.1043,.1059] | 1149337380 |
| 15/112 | .3422 [.3417,.3429] | .1333 [.1332,.1334] | .1032 [.1030,.1036] | .1986 [.1986,.1987] | 1150948410 |
| 15/128 | .1478 [.1459,.1489] | .1475 [.1472,.1487] | .0899 [.0898,.0907] | .2038 [.2038,.2044] | 1150436100 |
| 31/48 | 1.0826 [1.0823,1.0865] | .2076 [.2046,.2077] | .1961 [.1955,.1971] | .3434 [.3430,.3435] | 4914964410 |
| 31/64 | .1958 [.1911,.2014] | .1956 [.1928,.1974] | .1382 [.1382,.1390] | .3847 [.3847,.3848] | 4914003870 |
| 31/128 | .3783 [.3763,.3802] | .3801 [.3791,.3828] | .2610 [.2588,.2614] | .7590 [.7529,.7591] | 4908420720 |
| 17/48 | .3409 [.3392,.3480] | .0801 [.0799,.0801] | .0787 [.0786,.0788] | .1174 [.1171,.1180] | 1476915180 |
| 3/48 | .0185 [.0181,.0190] | .0150 [.0149,.0157] | .0143 [.0142,.0148] | .0262 [.0260,.0265] | 46048320 |

Matcher tests use the same protocol, alternating LEGACY/FULL AVX512, 30 passes, window 15, matcher range capped by the argument. Checksums and valid counts match:

| operation/range | LEGACY | FULL | checksum / valid |
|---|---:|---:|---:|
| matcher/112 | 1.1454 [1.1276,1.4192] | .6284 [.6281,.8153] | 1068780 / 634 |
| matcher/128 | .7760 [.7738,.7796] | .6659 [.6626,.6671] | 1249530 / 607 |
| matcher-sub/112 | 1.2033 [1.2017,1.2081] | .7477 [.7459,.7498] | 1067190 / 634 |
| matcher-sub/128 | .8861 [.8857,.8883] | .7785 [.7774,.7800] | 1244400 / 607 |

FULL improves the tail-heavy cases versus same-revision LEGACY, and the full-tile cases versus both controls, without a measured representative regression. FULL vs TAILS at 15/32 has overlapping spreads, so no difference is claimed there. FULL beat AVX2 in the measured narrow ranges on this run; the earlier report's AVX2 advantage applies to the legacy AVX512 kernel, not the selected FULL candidate. Alternate variants remain available. No claim is made for unmeasured workloads or historical binaries.

## Assembly and limitations

Release FULL object disassembly contains XMM, YMM and ZMM `vdbpsadbw`; the inspected ZMM inner loop accumulates with register `vpaddw`, and widening/store paths contain permutation/extraction and `vpmovzxwd`. Vector stack references exist, including ZMM store/reload in other code paths; not all are proven hot-loop accumulator spills. No blanket no-spill or throughput claim. Exact five-byte row guard is preserved; entry label does not mean every call executes AVX512, since right-edge safety falls back to SSE.

Optional TBB performance timing and guard pages were omitted; no full sweep, redesign, privileged changes, or GitHub Actions. Test and benchmark execution was well below 30 minutes. No hardware stop signal observed; no agent-started background process remains.
