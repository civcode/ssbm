# Status
Turn holder: Chat AI (handoff 0003 closed; no open handoff)
Working branch: master
Milestone: C completed; D — intentional correctness and pipeline semantics awaiting Human User approval.
Known-good hardware source: 35d5a81753f4c9d89d1435bf1b1d0d6a7d81a7a8 (report 0003: 66/66 Release, 14/14 targeted ASan/UBSan; no golden changes).
Handoffs 0001–0003 closed; corresponding reports under .ai/reports/.
Measured defaults: FULL AVX512 SAD; SSE2/AVX2 subpixel REGISTER; AVX512 subpixel PAIR; AVX2 Sobel PACK; AVX512 Sobel NARROW.
Workstation: Ryzen 9 9950X, Ubuntu 24.04, GCC 13.3, OpenCV 4.6, TBB 2021.11; checkout ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/ verified by agent; all 40 still-available prior logs recovered; 0003 evidence stored locally.
Stage: integration; default 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; standing rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Open decisions for D: full-precision subpixel selection (retain public scratch layout), true Sobel fourth row, sequential prefilter consumption, two-minima/plateau/tie behavior, uniqueness threshold (15 vs 0.15 and zero-cost tie), exact configured disparity count and border clipping. No behavior changes authorized yet.
Remaining safety limitation: portable baseline wrappers for direct ISA entries; logical ROI overread guard-page coverage not established.
Next: obtain Human User approval for specific semantic changes; Chat AI implements isolated approved fixes and independent tests; then handoff 0004. If deferred, proceed with bit-exact tuning only after user direction.
