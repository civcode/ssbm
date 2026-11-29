# Report 0003 — subpixel and Sobel candidates

**Tier 2; completed.** Candidate source `c845cafd545c39bd25ed4df524bc0c90275f8171`; validated final source `35d5a81753f4c9d89d1435bf1b1d0d6a7d81a7a8`. The final changes select the already-tested PAIR variant as the CMake/source fallback default and document all selections. Known-good is limited to the checks and workstation below. No behavioral or golden changes.

Checkout `~/workspace/ssbm`, local ignored archive `out/handoff-0003/`. Created and verified ignored `out/handoff-0001/`, `0002/`, `0003/`. Recovered all 13 still-available `/tmp/ssbm-*` 0001 files and all 27 `/tmp/ssbm-0002-*` files (including disassembly), copied without overwriting or deleting originals; no additional missing files are known, although already-deleted temporary evidence cannot be reconstructed. New raw build/test/benchmark and disassembly logs are in `out/handoff-0003/`, not staged. Unrelated `.env` untouched.

Ryzen 9 9950X, 16 cores/32 logical CPUs, Linux x86-64 7.0.0-44-generic, GCC 13.3.0, CMake 3.28.3, OpenCV 4.6.0, TBB 2021.11.0. Allowed affinity 0-31; timings pinned CPU 0, sequential, one application thread. Release `-O3 -DNDEBUG`, C++17; FULL AVX512 SAD throughout. No host settings modified.

## Correctness and configurations

Three sequential Release builds with AVX2/AVX512 ON and TBB OFF: LEGACY (both subpixel register options OFF, AVX512 subpixel LEGACY, both Sobel options OFF), REGISTER (both register ON, AVX512 REGISTER, both Sobel ON), PAIR (same but AVX512 PAIR). Each built and passed CTest **11/11**, zero failed/skipped. Actual backend and printed options confirmed, including SAD variant 2 and subpixel IDs 0/1/2. Independent regression exercised scalar, SSE2, AVX2 and AVX512; SAD oracle/edge coverage from report 0002, subpixel 8/16/24/32 including scratch layout, guards, exact shifted right footprint and invalid footprint, and per-pixel legacy Sobel oracle across odd dimensions, vector/tail transitions, strided ROI/destination and ftzero 0,1,31,63,127,128,255.

Debug ASan/UBSan (`-fsanitize=address,undefined -fno-omit-frame-pointer`, both ISAs ON) REGISTER and PAIR each passed targeted `simd_baseline|edge|sad31|sad17|flush_repro` **7/7**, zero failed/skipped. After selection fresh Release builds with defaults: sequential both ISAs ON, SSE-only both OFF, TBB both ON each passed **11/11**, zero failed/skipped; default output printed SSE2/AVX2 register=1, AVX512 subpixel ID=2, both Sobel options=1. Sanitizer PAIR build used the same selected explicit values. No unapproved expectation changes.

## Timings

Fresh alternating processes pinned CPU 0; fixed 640x480/1000-point workload, seed 987654321, 2 warmups. `taskset -c 0 ./build_0003_<legacy|register|pair>/simd_baseline --bench <operation> <backend> <width> 128 <passes>`. Values are ms/pass median [min,max]; subpixel uses **3 runs x 100 passes**. SSE2/AVX2 use legacy then register; AVX512 uses legacy, register, pair. All row checksums matched across variants/backends; valid=0 (low-level). Different observed performance is not attributed to clock or compiler causes without evidence.

| width | backend | legacy | register | pair | checksum |
|---|---|---:|---:|---:|---:|
| 8 | SSE2 | .06024 [.06000,.06101] | .02721 [.02717,.02737] | — | 845019000 |
| 8 | AVX2 | .05057 [.05047,.05083] | .02634 [.02625,.02636] | — | 845019000 |
| 8 | AVX512 | .04237 [.03868,.05065] | .01959 [.01932,.02445] | .02109 [.01936,.02319] | 845019000 |
| 16 | SSE2 | .08271 [.08246,.08286] | .03149 [.03141,.03160] | — | 3357787600 |
| 16 | AVX2 | .07305 [.07298,.07319] | .03053 [.03048,.03073] | — | 3357787600 |
| 16 | AVX512 | .07283 [.07282,.07286] | .03075 [.03054,.03083] | .03044 [.03043,.03054] | 3357787600 |
| 24 | SSE2 | .20775 [.20765,.20790] | .06965 [.06959,.06976] | — | 7535407000 |
| 24 | AVX2 | .13993 [.13973,.14005] | .04919 [.04911,.04922] | — | 7535407000 |
| 24 | AVX512 | .14367 [.14353,.14373] | .04915 [.04892,.04916] | .04250 [.04223,.04251] | 7535407000 |
| 32 | SSE2 | .15574 [.15546,.15608] | .09060 [.09057,.09081] | — | 3822201900 |
| 32 | AVX2 | .18392 [.18380,.19246] | .05720 [.05711,.05742] | — | 3822201900 |
| 32 | AVX512 | .18965 [.18933,.19076] | .05713 [.05705,.05717] | .04709 [.04692,.04764] | 3822201900 |

Sobel 3 alternating runs x 500 passes, whole-image hash outside timing `5000995342016415597`, valid=0 in every cell; SSE2 is an unchanged reference, its two builds differ only in unrelated options.

| backend | legacy | optimized |
|---|---:|---:|
| SSE2 | .02109 [.02105,.02114] | .02114 [.02113,.02123] |
| AVX2 | .01484 [.01480,.01703] | .01157 [.01157,.01171] |
| AVX512 | .01036 [.01035,.01038] | .00798 [.00792,.00799] |

Matcher-sub, prefilter OFF: 3 alternating runs x 50 passes, ws15; AVX512 order legacy/register/pair then AVX2 legacy/register. Checksum/valid identical within each range. This does **not** measure Sobel.

| range/backend | legacy | register | pair | checksum / valid |
|---|---:|---:|---:|---:|
| 112 AVX512 | .74572 [.74458,.97172] | .66471 [.66432,.86952] | .66187 [.65771,.85315] | 1778650 / 634 |
| 112 AVX2 | .92240 [.92209,.94967] | .84405 [.84347,.84476] | — | 1778650 / 634 |
| 128 AVX512 | .78634 [.77710,1.00253] | .69807 [.69643,.86400] | .69258 [.69128,.90114] | 2074000 / 607 |
| 128 AVX2 | 1.00038 [.98985,1.11932] | .92818 [.92132,.93401] | — | 2074000 / 607 |

Because initial AVX512 matcher spreads overlap, repeated 5 alternating fresh processes x 100 passes: 112 legacy .74937 [.74410,.99618], register .66974 [.66376,.86831], pair .65851 [.65747,.68286], checksum 3557300 / 634; 128 legacy .77374 [.77224,.77901], register .69837 [.69476,.69936], pair .69342 [.69189,.70558], checksum 4148000 / 607. The 112 legacy/register spreads overlap, as do register/pair; no difference is asserted for those comparisons. PAIR vs legacy does not overlap in this repeat. For 128 register/pair overlap; no measurable difference claimed.

Selected SSE2 and AVX2 subpixel REGISTER, AVX512 PAIR, AVX2 Sobel PACK and AVX512 Sobel NARROW. PAIR's 24/32 kernel gains over REGISTER are clear without a measured narrow-width regression; SSE2/AVX2 register and each Sobel candidate improve their tested cases. Controls remain available. No full sweep, matcher without subpixel, separate SAD control, or TBB performance timing; performance conclusions are restricted to measured cases.

## Assembly and limitations

Release object disassembly archived locally. SSE has `psadbw`/`paddq`; AVX2 and AVX512 use `vpsadbw`/`vpaddq`. Source reduces after the row loop; inspected PAIR 24/32 out-of-line bodies use ZMM operations and have no vector stack references, though that does not prove all callers or paths spill-free. SSE/AVX2 and narrow AVX512 functions contain vector stack accesses; their exact hot-loop impact was not fully classified. AVX2 Sobel contains `vpackuswb` and `vpermq`; AVX512 uses `vpmovwb` narrowing. No blanket throughput or no-spill claim.

ASan does not establish absence of logical ROI overreads inside a parent allocation; no guard-page test. Legacy modulo-65536 subpixel cost, SIMD Sobel fourth-row reuse, scalar tails, uniqueness and sequential prefilter behavior are intentionally unchanged. ISA direct-call portability caveat remains as in report 0001. Test/benchmark execution remained well under 30 minutes; no safety stop signal, GitHub Actions, privileged changes, or agent-started background process.
