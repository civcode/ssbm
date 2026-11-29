# Status
Turn holder: Chat AI (handoff 0002 closed; no open handoff)
Working branch: master
Milestone: B completed; C — subpixel kernels and Sobel packing in preparation.
Known-good hardware source: 2bea78d72ff75e1251de5ce638440ec66b44e045 (report 0002; 66/66 Release, 14/14 targeted ASan/UBSan; FULL selected).
Reports: .ai/reports/report-0001.md and .ai/reports/report-0002.md.
Workstation: Ryzen 9 9950X, Ubuntu 24.04, GCC 13.3, OpenCV 4.6, TBB 2021.11; checkout ~/workspace/ssbm.
Archive: user approved in-checkout, git-ignored out/handoff-NNNN/ per handoff. Copy still-available prior logs from /tmp during the next agent turn; recovery not yet verified.
Stage: integration; default hardware test budget 30 minutes/agent turn.
Roadmap: .ai/ROADMAP.md; standing rules .ai/PROJECT.md; protocol .ai/WORKFLOW.md.
Open decisions: intentional algorithmic changes separately in milestone D; portable baseline wrappers for high-level direct ISA calls remain deferred.
Next: Chat AI prepares milestone C and opens handoff 0003 after implementation and available checks.
