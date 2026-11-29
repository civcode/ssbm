# Status
Turn holder: Coding Agent — open handoff 0007 (Tier 2)
Working branch: master
Milestone: E2a complete; E2b bounded filtered SAD and internal range processing prepared.
Known-good hardware source: 5290c2f53963efd1b14b48afbfa147b2880a38bb (report 0006: 77/77 Release, 21/21 targeted sanitizer, 56/56 oracle comparisons).
Handoffs 0001–0006 closed; reports under .ai/reports/.
Measured defaults: FULL SAD, AVX512 sliding/wide ON, AVX2 exact ON, AVX2 eight-only sliding OFF, fixed512 OFF; SSE2/AVX2 REGISTER, AVX512 PAIR, Sobel PACK/NARROW.
Candidate f00e3ea53e5638682b653624b4f44deee85633bc: bounded AVX2/AVX512 options OFF pending measurement; exact AVX512 helper blobs 512 guard cases optimized and sanitized; integrated AVX2/OpenCV/TBB unverified here.
Workstation: Ryzen 9 9950X, GCC 13.3, OpenCV 4.6, TBB 2021.11; ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; current out/handoff-0007/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Remaining: F overhead, portable direct ISA wrappers and full-library ROI guard coverage; further AVX2/SSE4.1/larger tiles only as measured value warrants.
Next: agent validates shared matcher and filtered options, selects defaults, pushes report-0007; Chat AI resumes after relay.
