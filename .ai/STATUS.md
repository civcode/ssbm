# Status
Turn holder: Chat AI — handoff 0009 completed and accepted; no open handoff.
Working branch: master
Milestone: F2 diagnostic validation complete; forward-minima optimization opportunity identified.
Known-good hardware source: ed3667cc01bd40f0b0ffab3715e9caa2b949644f (report 0009: 55/55 Release, 40/40 independent golden comparisons, 7/7 targeted sanitizer plus instrumented run).
Handoffs 0001–0009 closed; reports under .ai/reports/.
Measured defaults: FULL SAD, AVX512 sliding/wide ON, AVX2 exact ON; eight-only, fixed512, bounded SAD and scratch OFF; reverse minimum ON; REGISTER/PAIR, Sobel PACK/NARROW; profiling OFF.
Diagnostic 0009: forward minima largest measured interval in AVX512 15/120 and 15/128; AVX2 31/128 dominated by SAD. Software timers perturb execution; no exact production percentages. perf access denied; no privileged changes.
Workstation: Ryzen 9 9950X, GCC 13.3, OpenCV 4.6, TBB 2021.11; ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; most recent out/handoff-0009/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Remaining limitations: full-library logical ROI protection, physically unsupported CPU, TBB race sanitizer and full release matrix not established.
Next: recommend one narrowly scoped bit-exact forward-minima experiment with normal-build A/B measurements, then consider release candidate; await Human User decision whether to continue integration or advance stage. No new handoff yet.
