# Status
Turn holder: Coding Agent — open handoff 0009 (Tier 2)
Working branch: master
Milestone: F1 complete; F2 software-timer diagnostics and optimization exit assessment prepared.
Known-good hardware source: d5131d93b1ceb300c88de8eb9f9dcf1a30fba40e (report 0008: selected and alternate Release/oracle/sanitizer checks passed).
Handoffs 0001–0008 closed; reports under .ai/reports/.
Measured defaults: FULL SAD, AVX512 sliding/wide ON, AVX2 exact ON; eight-only, fixed512, bounded SAD and scratch OFF; reverse minimum ON; REGISTER/PAIR, Sobel PACK/NARROW.
Candidate 25635eb8611a6f41b5e8517e08208cbdc45f4abb: diagnostic-only SSBM_MATCHER_PROFILE OFF; timer helper tested locally optimized/sanitized, integration unverified. perf denied; no privileged changes.
Workstation: Ryzen 9 9950X, GCC 13.3, OpenCV 4.6, TBB 2021.11; ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; current out/handoff-0009/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Remaining: approximate stage attribution, decision on further optimization vs release-candidate validation; full-library ROI, physically unsupported CPU and race sanitizer coverage limited.
Next: agent validates normal/diagnostic builds and measures stage timing/overhead, pushes report-0009; Chat AI resumes after relay. Human User decides whether to advance stage.
