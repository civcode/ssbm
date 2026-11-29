# Status
Turn holder: Coding Agent — open handoff 0008 (Tier 2)
Working branch: master
Milestone: E complete for representative integration workloads; F1 matcher scratch, reverse reduction and high-level ISA wrappers prepared.
Known-good hardware source: 82d3694b2ec3ec3e6826209eeca9812499454007 (report 0007: 99/99 Release, 72/72 oracle comparisons, 21/21 targeted sanitizers).
Handoffs 0001–0007 closed; reports under .ai/reports/.
Measured defaults: FULL SAD, AVX512 sliding/wide ON, AVX2 exact ON, eight-only OFF, fixed512 OFF, bounded SAD both OFF; REGISTER/PAIR, Sobel PACK/NARROW.
Candidate 17abe0c936d00ddf12351bd1746e2899d29fa0ce: scratch and reverse options OFF pending measurement; exact standalone helper hashes verified, 109093 cases passed optimized/sanitized. Full integration unverified locally.
Workstation: Ryzen 9 9950X, GCC 13.3, OpenCV 4.6, TBB 2021.11; ~/workspace/ssbm.
Archive: git-ignored out/handoff-NNNN/; current out/handoff-0008/.
Stage: integration; 30 minutes hardware tests per agent turn.
Roadmap: .ai/ROADMAP.md; rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Remaining: F1 validation, controlled TBB timing and profile; forward minima/locality only if evidence warrants; full-library logical ROI guard coverage and unsupported-machine execution remain limited.
Next: agent validates F1, selects measured options, pushes report-0008; Chat AI resumes after relay.
