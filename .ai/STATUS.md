# Status
Turn holder: Coding Agent — open handoff 0004 (Tier 2)
Working branch: master
Milestone: D — all six semantic changes approved by Human User; implementation prepared, integration and independent golden migration pending.
Known-good hardware source: 35d5a81753f4c9d89d1435bf1b1d0d6a7d81a7a8 (report 0003: 66/66 Release, 14/14 ASan/UBSan).
Handoffs 0001–0003 closed; reports under .ai/reports/.
Measured defaults unchanged: FULL AVX512 SAD; SSE2/AVX2 REGISTER; AVX512 PAIR; Sobel PACK/NARROW.
Workstation: Ryzen 9 9950X, Ubuntu 24.04, GCC 13.3, OpenCV 4.6, TBB 2021.11; checkout ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; current out/handoff-0004/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Candidate implementation/oracle through a6da86b6d920debd1c2a09caf7c2a55376f42e4b; exact raw headers tested optimized and ASan/UBSan: 5760 subpixel, 640000 packing lanes, 88573 minima, 75551 uniqueness, 810 partial SAD; all passed.
Full OpenCV/TBB unverified locally; old goldens intentionally unchanged pending independent comparison. Remaining ISA direct-entry portability and logical ROI coverage limitations.
Next: agent verifies corrected semantics, independently migrates goldens, measures baseline, pushes report-0004; Chat AI resumes after completion relay.
