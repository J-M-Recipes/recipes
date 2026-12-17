# Procyon: research notes and measurements

> **CLOSED / FAILED — Experiment ended December 17, 2026; research archived.**
> Procyon did not beat Pg67c. For one user it reached about 0.68× of Pg67c on the same weights and harness; it beat Pg67c only on cold prefill (about 1.13×), and it missed the 1.25× bar on every axis. Read [`POSTMORTEM.md`](POSTMORTEM.md) first.

Procyon was a clean-slate Rust and C++/CUDA inference engine for DeepSeek-V4.1-Flash on one DGX Station GB300 with an RTX PRO 6000 Blackwell sidecar. Google Antigravity wrote the code; Milo (our Hermes agent) ran and measured every job; GPT-6.3 Astra and DeepSeek V4.1 Flash reviewed results, with Gemini 4 Carbon and Kimi K3.1 Pro on request.

**This was research, not a recipe.** Procyon would have become a recipe here only if it soundly beat our production recipe, Pg67c (`recipes/dgx-station-gb300/deepseek-v4.1-flash-vllm-uva-dspark-sidecar/`): at least 1.25x on every headline axis without losing answer quality. It never did, and no further runs will be added.

- [`POSTMORTEM.md`](POSTMORTEM.md): final scoreboard against Pg67c on the same 1214 weights and harness, why it failed, and what carries forward.
- `notes/YYYY-MM-DD.md`: daily notes, December 9 to 17: what we measured, what worked, what did not, outside research (web findings marked unverified).
- `measurements/<run>.json`: the metrics block of each run's result, as Milo measured it.
- `reports/<run>.md`: the graded review of each run from December 15 to 17.
- `studies/`: two architecture briefs whose ideas move to our next stack: [`nvme-persistent-kv-cache.md`](studies/nvme-persistent-kv-cache.md) and [`tiered-memory-architectures.md`](studies/tiered-memory-architectures.md).

A script screens the notes for uncited measurements and private details. Notes before December 17 compare against Pg67c's historical numbers (1017 weights, a different tool), so their ratios read higher than the same-harness ones in the postmortem. Write-up: https://al-engr.com/procyon-milo-engine.html
