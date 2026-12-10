# Procyon: research notes and measurements

Procyon is a clean-slate Rust and C++/CUDA inference engine for DeepSeek-V4.1-Flash on one DGX Station GB300 with an RTX PRO 6000 Blackwell sidecar. Google Antigravity writes the code; Milo (our Hermes agent) runs and measures every job; Claude Fable 5.2 advises four times a day and runs a web research round each time.

**This is research, not a recipe.** Procyon becomes a recipe here only if it soundly beats our production recipe, Pg67c (`recipes/dgx-station-gb300/deepseek-v4.1-flash-vllm-uva-dspark/`): at least 1.25x for one user and parity at 8 and 32 users and on prefill.

- `notes/YYYY-MM-DD.md`: daily notes: what we measured, what worked, what did not, outside research (web findings marked unverified).
- `measurements/<job>.json`: the metrics block of each job's result, as Milo measured it.

Every Procyon number in the notes is checked by script against Milo's job reports before publishing. Procyon's numbers come from its own bench and Pg67c's from its harness, so ratios are indicative. Living write-up: https://al-engr.com/procyon-milo-engine.html
