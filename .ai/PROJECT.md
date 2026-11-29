# SSBM — project rules

> **First rule:** Work only in the agreed checkout and on copies of user data. Do not change host CPU/BIOS settings, voltages, clocks, power limits, thermal controls or privileged system configuration for benchmarks.

- C++17 sparse stereo block matching, OpenCV, optional TBB, scalar/SSE2/AVX2/AVX-512, CMake. Follow AI-Assisted Rapid Prototyping Workflow v1.4 and existing `AGENTS.md`.
- Chat AI is primary architect and implementer; local Coding Agent handles builds, runs, debugging and benchmarking. Tier 2 by default; Tier 1 only for locally dependent design or complex development.
- Working branch: `master`. One working directory: existing workstation checkout root; identify it and the private local archive at first local turn. No extra worktrees/clones unless necessary; clean up temporary ones. Never force-push or discard unrelated work.
- Read PROJECT.md and AGENTS.md at each turn; Chat AI also reads STATUS.md and checks open handoffs. Chat AI alone updates PROJECT.md (with Human User agreement) and STATUS.md.
- Exclusive writing ownership; handoffs numbered `.ai/handoffs/handoff-NNNN.md`, reports `.ai/reports/report-NNNN.md`. Only Human User may cancel an open handoff. Each agent turn ends with one pushed report and short completion message; no further commits. Chat AI-only work consumes no number.
- Use exact branch/revision/path in transfer prompt. Work autonomously within tier, escalate redesign from Tier 2, keep reports concise. See ROADMAP.md and WORKFLOW.md for the complete protocol.
- Local CMake/tests preferred; no GitHub Actions runs or automatic triggers unless explicitly requested.
- Preserve public API and ISA fallbacks unless authorized. Separate bit-exact optimizations from intentional behavior changes; use independent scalar oracle, boundary/ROI tests, and worst-case inputs. No assumed readable padding or unsupported ISA execution.
- Target workstation (historical reports Ryzen 9 9950X; confirm actual CPU). Optimize measured pipeline performance, not vector width alone.
- Project stage: integration (proposed, pending Human User agreement). Default hardware test budget: 30 minutes per agent turn (approved by Human User). Builds/static checks excluded. At limit stop starting cases and report omissions. Long matrices only at release candidate or explicit authorization.
- Replay identical workload; at least three fresh alternating runs per variant, median and spread, effective configuration and actual backend. Differences within spread are not measurable wins.
- Stop signals: machine-check/hardware errors, critical thermal shutdown warnings or hardware instability during run. Stop cooperatively, archive evidence, report `Stopped (safety)`; only Human User authorizes resumption. Record ordinary frequency variation and unrelated warnings. Leave no processes started by agent running.
- Keep private/bulky artifacts outside Git in local archive; commit only sanitized summaries and reproducible source/config. Respect user files, work on copies.
