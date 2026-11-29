# Status
Turn holder: Coding Agent — open handoff 0003 (Tier 2)
Working branch: master
Milestone: C — subpixel kernels and Sobel packing; candidates implemented, local validation/selection pending.
Known-good hardware source: 2bea78d72ff75e1251de5ce638440ec66b44e045 (report 0002: 66/66 Release, 14/14 targeted ASan/UBSan; FULL SAD selected).
Handoff 0001 and 0002 closed; reports .ai/reports/report-0001.md and report-0002.md.
Workstation: Ryzen 9 9950X, Ubuntu 24.04, GCC 13.3, OpenCV 4.6, TBB 2021.11; checkout ~/workspace/ssbm.
Archive: user-approved git-ignored out/handoff-NNNN/ per handoff; agent to create directories and recover surviving /tmp logs; recovery unverified.
Stage: integration; default 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; standing rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Chat AI candidate: 14e469373e28f4eb33d9cd798cd9cd48746e1f97; standalone exact header blobs tested optimized and sanitized (4800 subpixel cases, 640000 Sobel packing lanes); SSE2-only and AVX2-only tests passed. Full OpenCV integration unverified here.
Open decisions: authorize intentional algorithmic changes separately in D; portable baseline wrappers for high-level direct ISA calls deferred.
Next: agent validates and selects C candidates, pushes report-0003; Chat AI resumes after completion relay.
