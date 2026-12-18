#!/usr/bin/env python3
"""Apply Recipe 69 Phase W native GLP v3 steering hook to vllm@124544149d.

Design (Round 3 unanimous lock — fixes all 8-12 breaks in stock msuiche-dsv41.py):
- Never bypasses DeepseekV41ForConditionalGeneration / VL wrapper or Engram.
- Installs `r69_glp_steer.py` alongside `vllm/models/deepseek_v41/nvidia/`.
- When R69_GLP_PATH is unset or R69_GLP_ALPHA=0: zero hooks execute; literal
  unmodified stock path (0-ULP).
- When active:
  1. Projects attention write (`self.attn(...)`) before its mHC fold (spec v3).
  2. In `_run_layers`, folds `hidden_states` via `mhc_post_tilelang`, projects
     the 3D stream with stream-mean dot product (`hc_fold_pre_engram`), preserves
     `aux_hidden_by_layer` for DSpark, and passes `residual=None` while KEEPING
     `pre_mix` intact so layer `idx + 1` runs Engram on the steered stream!
  3. Also enforces `R69_GLP_KV_ISOLATED` fail-closed L3 KV namespace lock.
"""

from pathlib import Path
import shutil
import sys


def patch_once(path: Path, old: str, new: str) -> None:
    text = path.read_text()
    n = text.count(old)
    if n != 1:
        raise RuntimeError(f"{path}: expected 1 match, got {n}")
    path.write_text(text.replace(old, new, 1))


def main() -> None:
    if len(sys.argv) != 2:
        raise SystemExit(f"usage: {sys.argv[0]} <vllm_repo_root>")
    root = Path(sys.argv[1])
    here = Path(__file__).resolve().parent

    # 1. Copy standalone GLP steering helper into deepseek_v41/nvidia/
    dst_helper = root / "vllm/models/deepseek_v41/nvidia/r69_glp_steer.py"
    shutil.copy2(here / "r69_glp_steer.py", dst_helper)

    model_py = root / "vllm/models/deepseek_v41/nvidia/model.py"

    # 2. Layer-level optional attention-write projection hook (no-op unless active)
    patch_once(
        model_py,
        "        self.rms_norm_eps = config.rms_norm_eps\n"
        "        self.attn = _select_dsv4_attn_cls(vllm_config)(\n",
        "        self.rms_norm_eps = config.rms_norm_eps\n"
        "        self._r69_layer_idx: int = extract_layer_index(prefix)\n"
        "        self._r69_glp: Any = None\n"
        "        self.attn = _select_dsv4_attn_cls(vllm_config)(\n",
    )
    patch_once(
        model_py,
        "        x = self.attn(positions, x, None)\n",
        "        x = self.attn(positions, x, None)\n"
        "        if self._r69_glp is not None:\n"
        "            x = self._r69_glp.project_attn_write(self._r69_layer_idx, x)\n",
    )

    # 3. Attach R69GLPSteering inside DeepseekV4Model.__init__ (right after layers built)
    patch_once(
        model_py,
        "        self.engram_swa_prefix: str | None = None\n",
        "        self.engram_swa_prefix: str | None = None\n"
        "        from .r69_glp_steer import maybe_build_r69_glp\n"
        "        self._r69_glp = maybe_build_r69_glp(\n"
        "            num_layers=config.num_hidden_layers,\n"
        "            hidden_size=config.hidden_size,\n"
        "        )\n"
        "        if self._r69_glp is not None:\n"
        "            for _lyr in self.layers:\n"
        "                if hasattr(_lyr, '_r69_glp'):\n"
        "                    _lyr._r69_glp = self._r69_glp\n",
    )

    # 4. Post-layer HC fold + pre-Engram projection uniformly at the TOP of
    #    DeepseekV4DecoderLayer.forward (handles _run_layers, _run_replay_layers,
    #    write_kv, Engram, and aux_hidden_states at EVERY layer boundary including cut!).
    patch_once(
        model_py,
        "            previous_post = mhc_post_tilelang(x, residual, post_mix, res_mix)\n"
        "            if capture_previous_aux:\n"
        "                previous_aux = previous_post.mean(dim=1)\n"
        "            residual = self.engram(\n",
        "            previous_post = mhc_post_tilelang(x, residual, post_mix, res_mix)\n"
        "            if (\n"
        "                self._r69_glp is not None\n"
        "                and (self._r69_layer_idx - 1) in self._r69_glp.layers\n"
        "            ):\n"
        "                previous_post = self._r69_glp.project_folded_stream(\n"
        "                    self._r69_layer_idx - 1, previous_post\n"
        "                )\n"
        "            if capture_previous_aux:\n"
        "                previous_aux = previous_post.mean(dim=1)\n"
        "            residual = self.engram(\n",
    )
    patch_once(
        model_py,
        "        else:\n"
        "            # The collapse already reads the post-mapped streams, so the mean\n",
        "        elif (\n"
        "            self._r69_glp is not None\n"
        "            and (self._r69_layer_idx - 1) in self._r69_glp.layers\n"
        "        ):\n"
        "            assert isinstance(x, torch.Tensor), (\n"
        "                'R69 GLP requires finalized MoE output at steered layer boundary'\n"
        "            )\n"
        "            if self.fuse_mhc_all_reduce:\n"
        "                x = boundary_all_reduce(x)\n"
        "            previous_post = mhc_post_tilelang(x, residual, post_mix, res_mix)\n"
        "            previous_post = self._r69_glp.project_folded_stream(\n"
        "                self._r69_layer_idx - 1, previous_post\n"
        "            )\n"
        "            if capture_previous_aux:\n"
        "                previous_aux = previous_post.mean(dim=1)\n"
        "            residual = previous_post\n"
        "            post_mix, res_mix, x, attn_pre = mhc_pre(\n"
        "                residual,\n"
        "                self.hc_attn_fn,\n"
        "                self.hc_attn_scale,\n"
        "                self.hc_attn_base,\n"
        "                self.rms_norm_eps,\n"
        "                self.hc_eps,\n"
        "                self.hc_eps,\n"
        "                self.hc_post_alpha,\n"
        "                self.hc_sinkhorn_iters,\n"
        "                pre_mix=pre_mix,\n"
        "                norm_weight=self.attn_norm.weight,\n"
        "                norm_eps=self.attn_norm.variance_epsilon,\n"
        "            )\n"
        "        else:\n"
        "            # The collapse already reads the post-mapped streams, so the mean\n",
    )

    # 5. Also steer final layer inside _collapse if end_layer - 1 is in glp.layers
    patch_once(
        model_py,
        "        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)\n"
        "        if self.end_layer in self.aux_hidden_state_layers:\n",
        "        hidden_states = mhc_post_tilelang(hidden_states, residual, post_mix, res_mix)\n"
        "        if self._r69_glp is not None and (self.end_layer - 1) in self._r69_glp.layers:\n"
        "            hidden_states = self._r69_glp.project_folded_stream(\n"
        "                self.end_layer - 1, hidden_states\n"
        "            )\n"
        "        if self.end_layer in self.aux_hidden_state_layers:\n",
    )

    print("Applied Recipe 69 Phase W GLP v3 steering overlay cleanly.")


if __name__ == "__main__":
    main()
