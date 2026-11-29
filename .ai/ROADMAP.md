# SIMD optimization roadmap

## Objective and baseline

Reduce SAD and subpixel matching latency and improve prefilter throughput, with measurable end-to-end benefit on the user's workstation. Keep scalar, SSE2, AVX2 and AVX-512 support. Start from source revision `003a4f91a4684264186b9c7fd8e08c422770df05` on `master`; historical reports under benchmarks/ and REPORT_128spike.md are context, not a freshly established known-good baseline.

No optimization is accepted merely because it uses a wider vector. Compare on the same workload. Separate intentional behavior changes from bit-exact optimizations. Preserve public interfaces initially.

## A — trustworthy baseline and safety

**Chat AI:** prepare targeted regression tests and benchmark improvements: exact effective disparity ranges including 16/32/48, independent scalar SAD oracle, deterministic maximum-contrast/flat/random cases, odd windows including 1/3/15/17/31/33, strided/ROI and border cases. Assert all SAD outputs and report subpixel costs as well as final disparity. Fix backend labeling so a forced or fallback path cannot masquerade as another ISA. Preserve historical golden tests separately.

Address safety independently: AVX-512 XCR0 mask 0xE6 and required CPUID bits; baseline-compiled capability detection and validated forced overrides; consistent window/range contracts; correct boundary-safe loads and keypoint/reference bounds. Check AVX2 zero row-chunk case and public direct calls. No assumed readable padding. Document any newly rejected inputs.

**Local agent (Tier 2):** build Release and targeted sanitizer configuration, run existing and new tests, verify actual CPU/ISA/build settings, capture short baseline for SAD, subpixel, prefilter and matcher. Use historical 640x480/1000-keypoint synthetic workload and a short representative window/range subset. Record checkout and private archive. Resolve ordinary integration issues.

**Exit:** reproducible baseline identified by revision, actual ISA paths verified, tests/results documented, safety issues corrected or explicitly scoped out with safe input restrictions. No speedup claim yet.

## B — AVX-512 SAD core and tails (highest priority)

**Chat AI:** implement isolated variants with common scalar contract and no public interface change.

- Replace byte-wise 16/32/48 disparity remainder with 128/256-bit VDBPSADBW or suitable AVX2 sliding-SAD helpers (48 = 32+16 initially). Verify lane order, load extents, odd windows and tails. Safe boundary path or masked loads.
- Prototype overlapping four-pixel horizontal remainder for ws%4==3, subtract duplicate difference, retain 16-bit accumulators and simplify flush. Handle windows 1 and 3 explicitly; ensure chunk capacity including overlap arithmetic.
- Reduce unnecessary 32-bit tail accumulators and reordering/widening; consider single-chunk fast path. Keep baseline selectable for comparisons.

**Local agent (Tier 2):** build/correct variants, compare against independent scalar and golden tests, benchmark individually and together with representative 15/17/31 windows and 16/32/48/64/112/128 exact ranges (short subset per turn). Inspect emitted instructions and spills where relevant.

**Exit:** exact SAD including tails, safe loads, improvement outside spread in targeted cases without meaningful representative regression; otherwise retain baseline.

## C — subpixel kernels and Sobel packing

**Chat AI:** implement seven independent register-resident PSADBW accumulators for SSE2/AVX2/AVX-512; reduce once per candidate at end, reuse central right vector, specialize 8/16/24/32 widths and use safe partial loads. Preserve legacy modulo-65536 results initially with independent wrap-aware tests. Evaluate two-row ZMM processing separately. For Sobel: AVX-512 clamp/narrow and two stores; AVX2 full-width pack/permutation; hoist invariants; preserve existing SIMD-vs-tail outputs for performance-only step. Check unaligned and odd image sizes.

**Local agent (Tier 2):** build/test batch, inspect assembly for reductions, spills and stores, benchmark kernels and matcher with subpixel on/off. Compare deltas/spread; reject slower candidates.

**Exit:** bit-exact legacy behavior for performance-only variants, safe borders, measured benefit where retained.

## D — intentional correctness and pipeline semantics

**Chat AI:** prepare isolated changes/tests for true 32-bit subpixel SAD, Sobel fourth-row error (srow2 instead of srow3 in SIMD), sequential prefilter computed then ignored, and local minima selection (initial invalid minimum, flat/plateau handling, second-minimum replacement). User approved all six behavior changes: strict 15% relative threshold (including equal-zero tie), full precision subpixel selection, true fourth row, sequential prefilter, deterministic two-minimum plateau policy with flat rejection, exact configured disparity count. Check nDisparities multiples of 8 vs effective multiples of 16 and ties. Each behavior change explains affected golden outputs; do not regenerate expected data to hide regressions.

**Local agent (Tier 2):** verify authorized fixes independently, measure reverse-check frequency and pipeline effects separately, compare sequential/TBB where contracts agree.

**Exit:** user-approved behavior, independent expected results, recorded intentional changes and known-good baseline. Safety fixes in A do not wait for D.

## E — CPU-specific tuning and wider applicability

**Chat AI:** prioritize E1 exact 8-candidate/1..15 SAD tails and 128-wide tiles after report 0004 identified a large 120-vs-128 disparity timing gap. Keep keypoint placement fixed for cross-range measurements. E2a targets AVX2 all-count partials (eight-only candidate rejected in 0005) and AVX512 common-window specialization. E2b covers filtered-only SAD using internally propagated Sobel provenance, single-window accumulation for 17..31, and shared sequential/TBB range processing. Keep generic public entry points and safe edge/partial paths. Other bounded candidates: AVX-512 64 vs 128 tiles (192/256 only if promising), compile-time common window specializations, AVX2 tile/unroll, SSE4.1 MPSADBW backend (retain SSE2), prefiltered-only SAD with proven range 0..62 allowing full u16 accumulation through 31x31. Select filtered variant only after prefilter semantics are fixed and range guaranteed. Preserve generic raw-image path. Investigate mixed AVX-512/AVX2 dispatch for narrow ranges only with evidence.

**Local agent:** Tier 2 for implemented variants. Tier 1 study only when design decisions depend on local assembly, throughput, cache or frequency behavior and cannot be made productively by Chat AI; name decision and measurements, keep study prototypes out of production path. Compare short interleaved representative cases. Distinguish timing regimes; do not assign a cause to the 128 spike without evidence.

**Exit:** measured winners selected per useful workload, regressions avoided, unnecessary variants discarded.

## F — pipeline overhead and final integration

**Chat AI:** F1 implements task-private stack-first scratch and strict reverse-last reduction as separate controls, moves high-level direct ISA wrappers into baseline dispatch, and measures sequential/TBB with explicit concurrency caps. F1 validated: reverse reduction ON, scratch OFF, high-level wrappers baseline-compiled. F2 uses an opt-in sequential software-timer diagnostic after perf access was denied; prioritize only measured remaining overhead and avoid changing privileged settings. Profile before further forward-minima or locality redesign. Remove redundant SAD clearing for overwrite-only backends (retain scalar initialization); eliminate obsolete internal scratch allocations without breaking public API; hoist backend selection; share duplicated matcher logic where safe; reduce per-TBB-range allocations; investigate SIMD minima masks and spatial keypoint ordering only if profiling justifies them. Preserve output ordering and threading correctness. Dispatch per operation/range only with evidence.

**Local agent (Tier 2):** representative sequential/TBB builds, raw/prefiltered and subpixel on/off; profile relative time/reverse-check count; compare baseline vs selected optimizations. At release candidate or with user authorization expand to full window/disparity/thread/ISA matrix and real replayable data; no long sweep by default.

**Exit:** reproducible end-to-end improvement beyond noise on target workloads, correct outputs under agreed contract, fallback builds/tests pass, known-good revision recorded. User decides whether to stop.

## Measurement and acceptance

- Small representative subset per milestone: exact 16/32/48 tails, full tiles and border points for targeted work. Full matrix (windows 7/9/15/17/21/25/31/33, disparities 16..256 by 16, subpixel 8/16/24/32, TBB thread counts and layouts) only at release candidate or explicit permission.
- At least three fresh alternating runs per variant on identical input, same compiler/flags, affinity, thread count and backend. Median plus min/max or explicit spread; differences within spread are no measurable difference. Report effective configuration, actual ISA, checksum/valid count and correctness.
- Prefer measured improvement with bounded complexity. No numerical speedup guarantee before baseline. Historical 9950X results only as orientation.
- Short tables in numbered reports; private/bulky logs and profiles remain in the git-ignored `out/handoff-NNNN/` local archive inside the checkout, never committed. Report unmeasured cases. No GitHub Actions execution.

## Collaborative execution

Chat AI implements coherent batches, checks what it can, commits and pushes. Local agent is not default implementer. Label locally unverified code in handoffs. Batch related hardware checks and issue numbered handoffs only when warranted, exactly one tier. No pre-opened handoffs. Chat AI resumes after short completion message and inspection of pushed report; updates STATUS.md at end of each turn. Milestones are not a fixed count of agent turns. Reprioritize on measured bottlenecks.

## Decisions before execution

- Integration stage and default 30-minute hardware test budget per agent turn approved by Human User (limit, not effort estimate).
- Confirm actual workstation CPU in first local turn and use the existing checkout; record paths without committing sensitive details.
- Preserve legacy behavior in optimization-only milestones; all six milestone D semantic changes approved by Human User. Safety/bounds fixes independent.
