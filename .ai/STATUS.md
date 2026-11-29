# Status
Turn holder: Coding Agent — open handoff 0006 (Tier 2)
Working branch: master
Milestone: E1 complete; E2a all-count AVX2 partials and fixed-window AVX512 candidates prepared.
Known-good hardware source: 24a016a181f10a8718439df0ac598a657b9ce185 (report 0005: 77/77 Release, 21/21 targeted sanitizers, 32/32 oracle comparisons).
Handoffs 0001–0005 closed; reports under .ai/reports/.
Measured defaults: FULL SAD, AVX512 sliding and wide512 ON, eight-only AVX2 sliding OFF; SSE2/AVX2 REGISTER, AVX512 PAIR, Sobel PACK/NARROW.
Candidate ad55dfb3d3d71d490b430808ad73de0b246c18e3; both new options OFF pending measurement. Standalone tests 6300 partial +84 wide +36 narrow optimized/sanitized; 3150 AVX2-only. Full integration unverified.
Workstation: Ryzen 9 9950X, GCC 13.3, OpenCV 4.6, TBB 2021.11; ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; current out/handoff-0006/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Remaining E2b: filtered-only SAD with guaranteed input range; AVX2 tuning/SSE4.1 as warranted; F pipeline overhead and portable ISA wrappers. Full-library logical ROI guard coverage remains limited.
Next: agent validates and selects E2a options, pushes report-0006; Chat AI resumes after relay.
