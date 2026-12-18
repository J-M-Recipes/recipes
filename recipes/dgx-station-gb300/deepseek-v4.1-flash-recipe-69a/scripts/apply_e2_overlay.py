#!/usr/bin/env python3
"""Apply Recipe 69 E2 v2 Split-Bucket Hot/Cold MoE overlay to /models/recipe69-src/vllm-e2.

Round 3 hardened edition (idempotent against clean vllm@124544149d):
  - Offloads cold block scales (3.82 GiB on dp-q32-3712) off GPU HBM into pinned UVA
  - Selective FlashInfer autotune skip (`skip_ops={"flashinfer::trtllm_fp4_block_scale_moe"}`)
    around ONLY the cold bucket launch (active in both tuning and serving)
  - Clean two-phase `ColdBucket` (`begin` -> hot -> `finish`) + `Mxfp4MoEMethod.cold_bucket_cls`
  - Strict validation: required `content_sha256`, `model_config_sha256` check on seal,
    disjoint hot/cold expert counts across layers (no AutoTuner key aliasing),
    no empty partitions, no `cpu_offload_params` collision, duplicate shard-write rejection,
    permuted per-expert constants (alpha/beta/clamp/bias), direct `[H_l]` HBM allocation.

Touches 8 files:
  1. vllm/config/offload.py
  2. vllm/engine/arg_utils.py
  3. vllm/model_executor/offloader/base.py
  4. vllm/model_executor/offloader/uva.py
  5. vllm/v1/worker/gpu/model_runner.py
  6. vllm/model_executor/layers/fused_moe/routed_experts.py
  7. vllm/model_executor/layers/quantization/mxfp4.py
  8. vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py
"""
from __future__ import annotations

import sys
from pathlib import Path


def patch_file(root: Path, rel: str, replacements: list[tuple[str, str]]) -> None:
    fp = root / rel
    text = fp.read_text()
    for idx, (old, new) in enumerate(replacements):
        count = text.count(old)
        if count != 1:
            raise RuntimeError(
                f"{rel} anchor #{idx} matched {count} times (expected 1):\n{old[:200]!r}"
            )
        text = text.replace(old, new, 1)
    fp.write_text(text)
    print(f"Patched {rel} ({len(replacements)} hunks)", flush=True)


def main() -> int:
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("/models/recipe69-src/vllm-e2")

    # 1. vllm/config/offload.py
    patch_file(
        root,
        "vllm/config/offload.py",
        [
            (
                "import warnings\nfrom typing import Literal\n",
                "import hashlib\nfrom pathlib import Path\nimport warnings\nfrom typing import Literal\n",
            ),
            (
                """    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    \"\"\"
""",
                """    This allows distinguishing parameters like "w2_weight" and "w2_weight_scale".
    \"\"\"

    cpu_offload_expert_map: str | None = Field(default=None)
    \"\"\"Optional path to an explicit per-layer MoE hot/cold expert placement
    JSON plan for Split-Bucket offloading. When set, routed-expert weights
    and scales in planned layers are split at construction time into contiguous
    hot (HBM) and cold (offloaded) buckets.
    \"\"\"

    def compile_factors(self) -> CompileFactors:
        factors = get_compile_factors(self, ignored_factors={"cpu_offload_expert_map"})
        if self.cpu_offload_expert_map is not None:
            p = Path(self.cpu_offload_expert_map)
            digest = (
                hashlib.sha256(p.read_bytes()).hexdigest()
                if p.is_file()
                else f"missing:{self.cpu_offload_expert_map}"
            )
            factors["cpu_offload_expert_map_sha256"] = digest
        return factors
""",
            ),
            (
                """        # Warn if both backends have non-default values
        uva_active = self.uva.cpu_offload_gb > 0""",
                """        if self.uva.cpu_offload_expert_map is not None:
            if (
                self.offload_backend == "prefetch"
                or self.prefetch.offload_group_size > 0
            ):
                raise ValueError(
                    "cpu_offload_expert_map cannot be combined with prefetch offloading."
                )
            if self.uva.cpu_offload_params:
                raise ValueError(
                    "cpu_offload_expert_map cannot be combined with cpu_offload_params "
                    "(positional offloading is superseded by the explicit expert map)."
                )

        # Warn if both backends have non-default values
        uva_active = (
            self.uva.cpu_offload_gb > 0
            or self.uva.cpu_offload_expert_map is not None
        )""",
            ),
        ],
    )

    # 2. vllm/engine/arg_utils.py
    patch_file(
        root,
        "vllm/engine/arg_utils.py",
        [
            (
                '    cpu_offload_params: set[str] = get_field(UVAOffloadConfig, "cpu_offload_params")',
                '    cpu_offload_params: set[str] = get_field(UVAOffloadConfig, "cpu_offload_params")\n'
                '    cpu_offload_expert_map: str | None = UVAOffloadConfig.cpu_offload_expert_map',
            ),
            (
                """        offload_group.add_argument(
            "--cpu-offload-params", **uva_kwargs["cpu_offload_params"]
        )""",
                """        offload_group.add_argument(
            "--cpu-offload-params", **uva_kwargs["cpu_offload_params"]
        )
        offload_group.add_argument(
            "--cpu-offload-expert-map", **uva_kwargs["cpu_offload_expert_map"]
        )""",
            ),
            (
                """            uva=UVAOffloadConfig(
                cpu_offload_gb=self.cpu_offload_gb,
                cpu_offload_params=self.cpu_offload_params,
            ),""",
                """            uva=UVAOffloadConfig(
                cpu_offload_gb=self.cpu_offload_gb,
                cpu_offload_params=self.cpu_offload_params,
                cpu_offload_expert_map=self.cpu_offload_expert_map,
            ),""",
            ),
        ],
    )

    # 3. vllm/model_executor/offloader/base.py
    patch_file(
        root,
        "vllm/model_executor/offloader/base.py",
        [
            (
                """    def join_after_forward(self) -> None:  # noqa: B027
        \"\"\"Join streams after forward. Override in subclasses.\"\"\"
        pass""",
                """    def join_after_forward(self) -> None:  # noqa: B027
        \"\"\"Join streams after forward. Override in subclasses.\"\"\"
        pass

    def claim_expert_split(self, layer_name: str, num_experts: int):
        \"\"\"Return a LayerExpertSplit plan entry for `layer_name`, or None.\"\"\"
        return None

    def seal_expert_plan(self, model_path: str | None = None) -> None:
        \"\"\"Seal any active per-expert placement plan after target model load.\"\"\"
        return

    def debit_expert_offload_bytes(self, nbytes: int) -> None:
        \"\"\"Account for bytes offloaded by per-expert split placement.\"\"\"
        return""",
            ),
            (
                """        elif uva.cpu_offload_gb > 0:
            backend = "uva\"""",
                """        elif uva.cpu_offload_gb > 0 or uva.cpu_offload_expert_map is not None:
            backend = "uva\"""",
            ),
            (
                """        return UVAOffloader(
            cpu_offload_max_bytes=int(uva.cpu_offload_gb * 1024**3),
            cpu_offload_params=uva.cpu_offload_params,
        )""",
                """        return UVAOffloader(
            cpu_offload_max_bytes=int(uva.cpu_offload_gb * 1024**3),
            cpu_offload_params=uva.cpu_offload_params,
            cpu_offload_expert_map=uva.cpu_offload_expert_map,
        )""",
            ),
        ],
    )

    # 4. vllm/model_executor/offloader/uva.py
    patch_file(
        root,
        "vllm/model_executor/offloader/uva.py",
        [
            (
                "from collections.abc import Generator\nfrom contextlib import nullcontext\n",
                "from collections.abc import Callable, Generator\n"
                "from contextlib import nullcontext\n"
                "from dataclasses import dataclass\n"
                "import hashlib\n"
                "import json\n"
                "from pathlib import Path\n"
                "from typing import Any\n",
            ),
            (
                "logger = init_logger(__name__)\n",
                """logger = init_logger(__name__)

_FP4_MOE_AUTOTUNE_OP = "flashinfer::trtllm_fp4_block_scale_moe"


@dataclass(frozen=True)
class LayerExpertSplit:
    \"\"\"Validated per-layer hot/cold expert partition.\"\"\"

    layer_name: str
    num_experts: int
    num_hot: int
    num_cold: int
    hot_expert_ids: tuple[int, ...]
    cold_expert_ids: tuple[int, ...]
    orig_to_slot: tuple[int, ...]  # orig_e -> [0..H-1] hot, [H..E-1] cold


class ColdBucket:
    \"\"\"Two-phase cold-bucket execution seam for Split-Bucket MoE.

    Implementations own the cold weights/scales (pinned UVA by default, or
    an out-of-tree peer GPU backend registered via Mxfp4MoEMethod.cold_bucket_cls).
    \"\"\"

    def begin(
        self,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        chunk_idx: int = 0,
    ) -> Any:
        return None

    def finish(
        self,
        ticket: Any,
        out_slice: torch.Tensor,
        cold_slice: torch.Tensor,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: Any,
        global_num_experts: int,
        topk: int,
        invoke_cold: Callable[..., Any],
    ) -> None:
        raise NotImplementedError

    def fingerprint(self) -> dict[str, Any]:
        return {"backend": type(self).__name__}

    def check(self) -> None:
        return


class UVAColdBucket(ColdBucket):
    \"\"\"Pinned-host CUDA UVA cold-expert bucket with cold scales off HBM
    and selective FlashInfer autotune skip on the cold kernel launch.
    \"\"\"

    def __init__(
        self,
        *,
        layer_name: str,
        num_hot: int,
        num_cold: int,
        owner: dict[str, torch.Tensor],
        w1_cold: torch.Tensor,
        w2_cold: torch.Tensor,
        w1_scale_cold: torch.Tensor,
        w2_scale_cold: torch.Tensor,
        w1_bias_cold: torch.Tensor | None = None,
        w2_bias_cold: torch.Tensor | None = None,
        alpha_cold: torch.Tensor | None = None,
        beta_cold: torch.Tensor | None = None,
        clamp_cold: torch.Tensor | None = None,
    ) -> None:
        self.layer_name = layer_name
        self.num_hot = num_hot
        self.num_cold = num_cold
        # Keep strong refs to backing pinned CPU tensors for the full graph lifetime
        self._owner = owner
        self.w1_cold = w1_cold
        self.w2_cold = w2_cold
        self.w1_scale_cold = w1_scale_cold
        self.w2_scale_cold = w2_scale_cold
        self.w1_bias_cold = w1_bias_cold
        self.w2_bias_cold = w2_bias_cold
        self.alpha_cold = alpha_cold
        self.beta_cold = beta_cold
        self.clamp_cold = clamp_cold

    def begin(
        self,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        *,
        chunk_idx: int = 0,
    ) -> None:
        # UVA launches after the hot kernel on the current stream
        return None

    def finish(
        self,
        ticket: Any,
        out_slice: torch.Tensor,
        cold_slice: torch.Tensor,
        x_quant: torch.Tensor,
        x_scale: torch.Tensor | None,
        remapped_ids: torch.Tensor,
        topk_weights: torch.Tensor,
        activation: Any,
        global_num_experts: int,
        topk: int,
        invoke_cold: Callable[..., Any],
    ) -> None:
        import os
        from contextlib import nullcontext
        from flashinfer.autotuner import autotune as _fi_autotune

        # Default (R69_SKIP_COLD_AUTOTUNE=1): pin cold UVA bucket to heuristic
        # tactic (-1) so multi-shape DP plans never profile cold UVA shapes.
        # Set R69_SKIP_COLD_AUTOTUNE=0 for 2-shape uniform plans (e.g. 291/93)
        # where tuning the single cold shape unlocks +25-29% C32 C2C throughput.
        _skip_cold = os.environ.get("R69_SKIP_COLD_AUTOTUNE", "1") != "0"
        _ctx = (
            _fi_autotune(False, skip_ops={_FP4_MOE_AUTOTUNE_OP})
            if _skip_cold
            else nullcontext()
        )
        with _ctx:
            invoke_cold(
                cold_slice,
                x_quant,
                x_scale,
                remapped_ids,
                topk_weights,
                self.w1_cold,
                self.w2_cold,
                activation,
                global_num_experts,
                self.num_cold,
                self.num_hot,
                topk,
                w1_scale=self.w1_scale_cold,
                w2_scale=self.w2_scale_cold,
                w1_bias=self.w1_bias_cold,
                w2_bias=self.w2_bias_cold,
                gemm1_alpha=self.alpha_cold,
                gemm1_beta=self.beta_cold,
                gemm1_clamp_limit=self.clamp_cold,
            )
        out_slice.add_(cold_slice)

    def fingerprint(self) -> dict[str, Any]:
        return {
            "backend": "uva",
            "layer_name": self.layer_name,
            "num_hot": self.num_hot,
            "num_cold": self.num_cold,
            "cold_scales_uva": True,
            "cold_autotune_skip_op": _FP4_MOE_AUTOTUNE_OP,
        }


class ExpertSplitPlan:
    \"\"\"Validated immutable per-expert placement plan loaded from JSON.\"\"\"

    def __init__(self, path: str, max_bytes: int = 0) -> None:
        p = Path(path)
        if not p.is_file():
            raise FileNotFoundError(
                f"cpu_offload_expert_map file not found: {path}"
            )
        raw_bytes = p.read_bytes()
        self.file_sha256 = hashlib.sha256(raw_bytes).hexdigest()
        data = json.loads(raw_bytes.decode("utf-8"))
        if not isinstance(data, dict) or data.get("schema_version") != 1:
            raise ValueError(
                f"Invalid expert map schema_version in {path}: "
                f"expected 1, got {data.get('schema_version') if isinstance(data, dict) else type(data)}"
            )
        expected_sha = data.get("content_sha256")
        if not isinstance(expected_sha, str) or len(expected_sha) != 64:
            raise ValueError(
                f"Expert map {path} is missing a valid 64-hex content_sha256."
            )
        body = {k: v for k, v in data.items() if k != "content_sha256"}
        canon = json.dumps(body, sort_keys=True, separators=(",", ":")).encode("utf-8")
        actual_sha = hashlib.sha256(canon).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Expert map content_sha256 mismatch in {path}: "
                f"expected {expected_sha}, got {actual_sha}"
            )
        self.plan_name: str = str(data.get("plan_name", p.name))
        self.model_config_sha256: str | None = data.get("model_config_sha256")
        self.max_bytes: int = max_bytes

        raw_layers = data.get("layers")
        if not isinstance(raw_layers, dict) or not raw_layers:
            raise ValueError(f"Expert map {path} has empty or invalid 'layers'")

        self.layers: dict[str, LayerExpertSplit] = {}
        hot_counts: set[int] = set()
        cold_counts: set[int] = set()
        for layer_name, spec in raw_layers.items():
            if not isinstance(spec, dict):
                raise ValueError(f"Invalid layer spec for {layer_name}")
            E = spec["num_experts"]
            if not isinstance(E, int) or isinstance(E, bool) or E <= 1:
                raise ValueError(f"Invalid num_experts for {layer_name}: {E!r}")
            cold_raw = spec["cold_expert_ids"]
            if not isinstance(cold_raw, list):
                raise ValueError(f"cold_expert_ids must be list for {layer_name}")
            if any(not isinstance(x, int) or isinstance(x, bool) for x in cold_raw):
                raise ValueError(f"Non-integer cold expert ID in {layer_name}")
            cold_ids = list(cold_raw)
            if len(cold_ids) != len(set(cold_ids)):
                raise ValueError(f"Duplicate cold expert IDs in {layer_name}")
            if any(x < 0 or x >= E for x in cold_ids):
                raise ValueError(f"Out-of-range cold expert ID in {layer_name} (E={E})")
            cold_set = set(cold_ids)
            cold_sorted = tuple(sorted(cold_set))
            hot_sorted = tuple(e for e in range(E) if e not in cold_set)
            H = len(hot_sorted)
            C = len(cold_sorted)
            if H == 0 or C == 0:
                raise ValueError(
                    f"Empty partition in {layer_name} (H={H}, C={C}): "
                    "planned layers must have both hot and cold experts."
                )
            if "num_hot" in spec and int(spec["num_hot"]) != H:
                raise ValueError(f"num_hot mismatch in {layer_name}")
            if "num_cold" in spec and int(spec["num_cold"]) != C:
                raise ValueError(f"num_cold mismatch in {layer_name}")
            hot_counts.add(H)
            cold_counts.add(C)
            orig_to_slot = [-1] * E
            for slot, e in enumerate(hot_sorted):
                orig_to_slot[e] = slot
            for offset, e in enumerate(cold_sorted):
                orig_to_slot[e] = H + offset
            assert all(s >= 0 for s in orig_to_slot)
            self.layers[layer_name] = LayerExpertSplit(
                layer_name=layer_name,
                num_experts=E,
                num_hot=H,
                num_cold=C,
                hot_expert_ids=hot_sorted,
                cold_expert_ids=cold_sorted,
                orig_to_slot=tuple(orig_to_slot),
            )

        # Prevent FlashInfer AutoTuner key aliasing (sm100_runner keys by num_local_experts,
        # not local_expert_offset or tensor residency)
        overlap = sorted(hot_counts & cold_counts)
        if overlap:
            raise ValueError(
                f"Expert map '{self.plan_name}' has overlapping hot and cold "
                f"expert counts across layers ({overlap}), which aliases FlashInfer "
                "autotuner keys between HBM and UVA buckets."
            )

        self.claimed: set[str] = set()
        self.sealed: bool = False
        self.debited_bytes: int = 0

    def claim(self, layer_name: str, num_experts: int) -> LayerExpertSplit | None:
        if self.sealed:
            return None
        entry = self.layers.get(layer_name)
        if entry is None:
            return None
        if entry.num_experts != num_experts:
            raise ValueError(
                f"Expert map count mismatch on {layer_name}: "
                f"plan has E={entry.num_experts}, layer has E={num_experts}"
            )
        if layer_name in self.claimed:
            raise RuntimeError(f"Expert map layer claimed twice: {layer_name}")
        self.claimed.add(layer_name)
        return entry

    def validate_model_config(self, model_path: str | None) -> None:
        if not self.model_config_sha256 or not model_path:
            return
        cfg_file = Path(model_path) / "config.json"
        if not cfg_file.is_file():
            return
        actual = hashlib.sha256(cfg_file.read_bytes()).hexdigest()
        if actual != self.model_config_sha256:
            raise ValueError(
                f"Expert map '{self.plan_name}' model_config_sha256 mismatch "
                f"for {cfg_file}: plan expects {self.model_config_sha256[:12]}, "
                f"loaded model has {actual[:12]}."
            )

    def seal(self, model_path: str | None = None) -> None:
        if self.sealed:
            return
        self.validate_model_config(model_path)
        self.sealed = True
        unclaimed = sorted(set(self.layers.keys()) - self.claimed)
        if unclaimed:
            raise RuntimeError(
                f"Expert map '{self.plan_name}' has {len(unclaimed)} unclaimed "
                f"layers after target model load (first 5: {unclaimed[:5]}). "
                "Check layer_name prefixes and model revision."
            )
        logger.info(
            "Sealed UVA expert split plan '%s' (sha=%s): claimed %d/%d layers, "
            "offloaded %s cold weights+scales.",
            self.plan_name,
            self.file_sha256[:12],
            len(self.claimed),
            len(self.layers),
            format_gib(self.debited_bytes),
        )
""",
            ),
            (
                """    def __init__(
        self,
        cpu_offload_max_bytes: int,
        cpu_offload_params: set[str] | None = None,
    ):
        self.cpu_offload_max_bytes = cpu_offload_max_bytes
        self.cpu_offload_bytes = 0
        self.cpu_offload_params = cpu_offload_params or set()

        self.pin_memory = should_pin_memory()
        self.uva_offloading = (
            is_uva_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        )""",
                """    def __init__(
        self,
        cpu_offload_max_bytes: int,
        cpu_offload_params: set[str] | None = None,
        cpu_offload_expert_map: str | None = None,
    ):
        self.cpu_offload_max_bytes = cpu_offload_max_bytes
        self.cpu_offload_bytes = 0
        self.cpu_offload_params = cpu_offload_params or set()

        self.pin_memory = should_pin_memory()
        self.uva_offloading = (
            is_uva_available() and not envs.VLLM_WEIGHT_OFFLOADING_DISABLE_UVA
        )
        self.expert_plan: ExpertSplitPlan | None = None
        if cpu_offload_expert_map is not None:
            if not (self.pin_memory and self.uva_offloading):
                raise RuntimeError(
                    "cpu_offload_expert_map requires pinned host memory and "
                    "working UVA offloading (functional_call fallback is unsupported)."
                )
            self.expert_plan = ExpertSplitPlan(
                cpu_offload_expert_map, max_bytes=cpu_offload_max_bytes
            )
            logger.info(
                "Loaded UVA expert split plan '%s' (%d layers, sha=%s)",
                self.expert_plan.plan_name,
                len(self.expert_plan.layers),
                self.expert_plan.file_sha256[:12],
            )

    def claim_expert_split(
        self, layer_name: str, num_experts: int
    ) -> LayerExpertSplit | None:
        if self.expert_plan is None:
            return None
        return self.expert_plan.claim(layer_name, num_experts)

    def seal_expert_plan(self, model_path: str | None = None) -> None:
        if self.expert_plan is not None:
            self.expert_plan.seal(model_path=model_path)

    def debit_expert_offload_bytes(self, nbytes: int) -> None:
        self.cpu_offload_bytes += nbytes
        if self.expert_plan is not None:
            self.expert_plan.debited_bytes += nbytes
            if (
                self.cpu_offload_max_bytes > 0
                and self.cpu_offload_bytes > self.cpu_offload_max_bytes
            ):
                raise RuntimeError(
                    f"UVA expert split offloaded {format_gib(self.cpu_offload_bytes)} "
                    f"exceeding cpu_offload_gb budget {format_gib(self.cpu_offload_max_bytes)}."
                )""",
            ),
            (
                """    def targets(self, param_name: str) -> bool:
        \"\"\"Whether `cpu_offload_params` selects the parameter `param_name`.\"\"\"
        # Dots match full segments only: "experts.w2_weight" matches
        # "mlp.experts.w2_weight" but not "mlp.experts.w2_weight_scale".
        return not self.cpu_offload_params or any(
            f".{param}." in f".{param_name}." for param in self.cpu_offload_params
        )""",
                """    def targets(self, param_name: str) -> bool:
        \"\"\"Whether `cpu_offload_params` selects the parameter `param_name`.\"\"\"
        # When an explicit per-expert placement plan is active, it exclusively
        # owns routed-expert offloading so positional wrap_modules never
        # double-offloads hot expert buckets.
        if self.expert_plan is not None:
            return False
        # Dots match full segments only: "experts.w2_weight" matches
        # "mlp.experts.w2_weight" but not "mlp.experts.w2_weight_scale".
        return not self.cpu_offload_params or any(
            f".{param}." in f".{param_name}." for param in self.cpu_offload_params
        )""",
            ),
        ],
    )

    # 5. vllm/v1/worker/gpu/model_runner.py
    patch_file(
        root,
        "vllm/v1/worker/gpu/model_runner.py",
        [
            (
                """            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            log_layer_backends(self.model, self.vllm_config.model_config)""",
                """            with self.jit_warmup_registry.activate():
                self.model = model or model_loader.load_model(
                    vllm_config=self.vllm_config,
                    model_config=self.vllm_config.model_config,
                )
            from vllm.model_executor.offloader import get_offloader

            get_offloader().seal_expert_plan(
                model_path=self.vllm_config.model_config.model
            )
            log_layer_backends(self.model, self.vllm_config.model_config)""",
            ),
        ],
    )

    # 6. vllm/model_executor/layers/fused_moe/routed_experts.py
    patch_file(
        root,
        "vllm/model_executor/layers/fused_moe/routed_experts.py",
        [
            (
                """        self.quant_method.create_weights(layer=self, **moe_quant_params)

        loader = self.shared_expert_online_loader""",
                """        self.quant_method.create_weights(layer=self, **moe_quant_params)
        self._expert_split_state = None
        self._cold_owner = None
        self._maybe_init_expert_split()

        loader = self.shared_expert_online_loader""",
            ),
            (
                """    def _flag_padding_for_reload(self) -> None:""",
                """    def _maybe_init_expert_split(self) -> None:
        from vllm.model_executor.layers.quantization.mxfp4 import (
            Mxfp4MoeBackend,
            Mxfp4MoEMethod,
        )
        from vllm.model_executor.offloader import get_offloader

        offloader = get_offloader()
        split = offloader.claim_expert_split(
            self.layer_name, self.moe_config.num_experts
        )
        if split is None:
            return

        # Fail-closed capability gates (Round 2/3 advisor contract)
        pc = self.moe_config.moe_parallel_config
        if pc.tp_size != 1 or pc.ep_size != 1 or pc.dp_size != 1:
            raise ValueError(
                f"Expert split on {self.layer_name} requires TP=EP=DP=1, "
                f"got TP={pc.tp_size} EP={pc.ep_size} DP={pc.dp_size}."
            )
        if pc.enable_eplb:
            raise ValueError(
                f"Expert split on {self.layer_name} cannot be combined with EPLB."
            )
        if self.moe_config.is_lora_enabled:
            raise ValueError(
                f"Expert split on {self.layer_name} cannot be combined with LoRA."
            )
        if self.expert_map_manager.num_fused_shared_experts > 0:
            raise ValueError(
                f"Expert split on {self.layer_name} does not support fused shared experts."
            )
        if getattr(self, "expert_substitution", None) is not None:
            raise ValueError(
                f"Expert split on {self.layer_name} does not support expert substitution."
            )
        if self.moe_config.has_bias:
            raise ValueError(
                f"Expert split on {self.layer_name} does not support biased MoE layers yet."
            )
        if not isinstance(self.quant_method, Mxfp4MoEMethod) or (
            self.quant_method.mxfp4_backend
            != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8
        ):
            raise ValueError(
                f"Expert split on {self.layer_name} currently requires "
                "Mxfp4MoEMethod with FLASHINFER_TRTLLM_MXFP4_MXFP8 backend, got "
                f"{type(self.quant_method).__name__} / "
                f"{getattr(self.quant_method, 'mxfp4_backend', None)}."
            )

        H_l = split.num_hot
        C_l = split.num_cold

        def _shrink_param_to_hot(param_name: str):
            orig = getattr(self, param_name)
            shape = tuple(orig.shape)
            dtype = orig.dtype
            device = orig.device
            attrs = dict(orig.__dict__)
            # Release full [E] GPU storage BEFORE allocating [H_l] so peak load HBM drops
            self.register_parameter(param_name, None)
            del orig
            hot_p = torch.nn.Parameter(
                torch.zeros((H_l, *shape[1:]), dtype=dtype, device=device),
                requires_grad=False,
            )
            for k, v in attrs.items():
                if k not in hot_p.__dict__:
                    setattr(hot_p, k, v)
            self.register_parameter(param_name, hot_p)
            return shape, dtype, device

        w13_shape, w13_dtype, w13_device = _shrink_param_to_hot("w13_weight")
        w2_shape, w2_dtype, _ = _shrink_param_to_hot("w2_weight")
        s13_shape, s13_dtype, _ = _shrink_param_to_hot("w13_weight_scale")
        s2_shape, s2_dtype, _ = _shrink_param_to_hot("w2_weight_scale")

        # When R69_PEER_COLD_SHM is active, the RTX PRO 6000 sidecar owns all
        # cold experts; skip pinning 65+ GiB of cold weights/scales in Grace RAM.
        import os as _r69_os

        if _r69_os.environ.get("R69_PEER_COLD_SHM"):
            self._cold_owner = {"peer_mode": True}
        else:
            # Allocate cold packed weights AND cold raw scales directly on pinned CPU
            # so cold block scales (3.82 GiB on dp-q32-3712) never sit on GPU HBM.
            w13_cold_cpu = torch.zeros(
                (C_l, *w13_shape[1:]), dtype=w13_dtype, device="cpu", pin_memory=True
            )
            w2_cold_cpu = torch.zeros(
                (C_l, *w2_shape[1:]), dtype=w2_dtype, device="cpu", pin_memory=True
            )
            s13_cold_raw_cpu = torch.zeros(
                (C_l, *s13_shape[1:]), dtype=s13_dtype, device="cpu", pin_memory=True
            )
            s2_cold_raw_cpu = torch.zeros(
                (C_l, *s2_shape[1:]), dtype=s2_dtype, device="cpu", pin_memory=True
            )
            self._cold_owner = {
                "w13": w13_cold_cpu,
                "w2": w2_cold_cpu,
                "s13_raw": s13_cold_raw_cpu,
                "s2_raw": s2_cold_raw_cpu,
            }
            offloader.debit_expert_offload_bytes(
                w13_cold_cpu.nbytes
                + w2_cold_cpu.nbytes
                + s13_cold_raw_cpu.nbytes
                + s2_cold_raw_cpu.nbytes
            )

        # Register immutable int32 logical->reordered slot LUT on GPU (non-persistent)
        lut_gpu = torch.tensor(
            split.orig_to_slot, dtype=torch.int32, device=w13_device
        )
        self.register_buffer("_expert_orig_to_slot", lut_gpu, persistent=False)

        self._expert_split_state = {
            "split": split,
            "num_hot": H_l,
            "num_cold": C_l,
            "orig_to_slot_cpu": split.orig_to_slot,
            "loaded_weights": {"w1": set(), "w3": set(), "w2": set()},
            "loaded_scales": {"w1": set(), "w3": set(), "w2": set()},
        }

    def _flag_padding_for_reload(self) -> None:""",
            ),
            (
                """        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        expert_data = param.data if full_load else param.data[expert_id]""",
                """        full_load = len(loaded_weight.shape) == 3
        if full_load:
            shard_dim += 1

        split_state = getattr(self, "_expert_split_state", None)
        if split_state is not None:
            if full_load:
                raise NotImplementedError(
                    f"Expert split on {self.layer_name} does not support "
                    "fused 3-D full_load checkpoints."
                )
            slot = split_state["orig_to_slot_cpu"][expert_id]
            H_l = split_state["num_hot"]
            peer_mode = bool(self._cold_owner and self._cold_owner.get("peer_mode"))
            if param is self.w13_weight:
                seen = split_state["loaded_weights"][shard_id]
                if expert_id in seen:
                    raise RuntimeError(
                        f"Duplicate weight shard write on {self.layer_name} "
                        f"shard={shard_id} expert_id={expert_id}"
                    )
                seen.add(expert_id)
                if slot >= H_l and peer_mode:
                    return
                expert_data = (
                    param.data[slot]
                    if slot < H_l
                    else self._cold_owner["w13"][slot - H_l]
                )
            elif param is self.w2_weight:
                seen = split_state["loaded_weights"][shard_id]
                if expert_id in seen:
                    raise RuntimeError(
                        f"Duplicate weight shard write on {self.layer_name} "
                        f"shard={shard_id} expert_id={expert_id}"
                    )
                seen.add(expert_id)
                if slot >= H_l and peer_mode:
                    return
                expert_data = (
                    param.data[slot]
                    if slot < H_l
                    else self._cold_owner["w2"][slot - H_l]
                )
            elif param is getattr(self, "w13_weight_scale", None):
                seen = split_state["loaded_scales"][shard_id]
                if expert_id in seen:
                    raise RuntimeError(
                        f"Duplicate scale shard write on {self.layer_name} "
                        f"shard={shard_id} expert_id={expert_id}"
                    )
                seen.add(expert_id)
                if slot >= H_l and peer_mode:
                    return
                expert_data = (
                    param.data[slot]
                    if slot < H_l
                    else self._cold_owner["s13_raw"][slot - H_l]
                )
            elif param is getattr(self, "w2_weight_scale", None):
                seen = split_state["loaded_scales"][shard_id]
                if expert_id in seen:
                    raise RuntimeError(
                        f"Duplicate scale shard write on {self.layer_name} "
                        f"shard={shard_id} expert_id={expert_id}"
                    )
                seen.add(expert_id)
                if slot >= H_l and peer_mode:
                    return
                expert_data = (
                    param.data[slot]
                    if slot < H_l
                    else self._cold_owner["s2_raw"][slot - H_l]
                )
            else:
                raise ValueError(
                    f"Unexpected split parameter '{weight_name}' on {self.layer_name}"
                )
        else:
            expert_data = param.data if full_load else param.data[expert_id]""",
            ),
        ],
    )

    # 7. vllm/model_executor/layers/quantization/mxfp4.py
    patch_file(
        root,
        "vllm/model_executor/layers/quantization/mxfp4.py",
        [
            (
                """class Mxfp4MoEMethod(FusedMoEMethodBase):""",
                """from vllm.model_executor.offloader.uva import UVAColdBucket


class Mxfp4MoEMethod(FusedMoEMethodBase):
    # Extension seam for out-of-tree cold-bucket backends (e.g. peer GPU sidecar)
    cold_bucket_cls = UVAColdBucket""",
            ),
            (
                """    def dequantize_weight(
        self, layer: torch.nn.Module
    ) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
        \"\"\"Yield `(experts, w13, w2)` dequantized MXFP4 experts, for online
        requantization.\"\"\"
        return dequantize_mxfp4_moe_weights(""",
                """    def dequantize_weight(
        self, layer: torch.nn.Module
    ) -> Iterator[tuple[slice, torch.Tensor, torch.Tensor]]:
        \"\"\"Yield `(experts, w13, w2)` dequantized MXFP4 experts, for online
        requantization.\"\"\"
        if getattr(layer, "_expert_split_state", None) is not None:
            raise NotImplementedError(
                "dequantize_weight is unsupported with expert split."
            )
        return dequantize_mxfp4_moe_weights(""",
            ),
            (
                """    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:
            return

        if is_weights_pre_processed():
            if self.mxfp4_backend != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
                raise RuntimeError(
                    "pre-processed weights require FLASHINFER_TRTLLM_MXFP4_MXFP8 "
                    f"moe backend, got {self.mxfp4_backend}"
                )
            self._build_moe_kernel(layer)
            return

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        w13_bias = getattr(layer, "w13_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)

        self._setup_kernel(layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)""",
                """    def _convert_mxfp4_tiled(
        self,
        layer: RoutedExperts,
        w13_src: torch.Tensor,
        w2_src: torch.Tensor,
        s13_src: torch.Tensor,
        s2_src: torch.Tensor,
        dest_device: torch.device,
        gpu_device: torch.device,
        tile: int = 16,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        \"\"\"Run TRT-LLM MXFP4 weight/scale conversion in bounded tiles (bit-exact).

        When dest_device is CPU, converts cold weights in-place into pinned CPU
        storage and stores converted cold scales in pinned CPU storage so zero
        cold bytes remain on GPU HBM.
        \"\"\"
        N = w13_src.shape[0]
        is_cpu_dest = dest_device.type == "cpu"
        w13_out = (
            w13_src if is_cpu_dest else torch.empty_like(w13_src, device=dest_device)
        )
        w2_out = (
            w2_src if is_cpu_dest else torch.empty_like(w2_src, device=dest_device)
        )
        s13_out: torch.Tensor | None = None
        s2_out: torch.Tensor | None = None
        s13_dtype = torch.float8_e4m3fn
        s2_dtype = torch.float8_e4m3fn

        for start in range(0, N, tile):
            end = min(N, start + tile)
            w13_t, w2_t, s13_t, s2_t, _, _ = (
                convert_weight_to_mxfp4_moe_kernel_format(
                    mxfp4_backend=self.mxfp4_backend,
                    experts_cls=self.experts_cls,
                    layer=layer,
                    w13_weight=w13_src[start:end].to(gpu_device, non_blocking=False),
                    w2_weight=w2_src[start:end].to(gpu_device, non_blocking=False),
                    w13_weight_scale=s13_src[start:end].to(
                        gpu_device, non_blocking=False
                    ),
                    w2_weight_scale=s2_src[start:end].to(
                        gpu_device, non_blocking=False
                    ),
                    w13_bias=None,
                    w2_bias=None,
                    activation_quant_key=self.activation_key,
                )
            )
            w13_out[start:end].copy_(w13_t.to(dest_device, non_blocking=False))
            w2_out[start:end].copy_(w2_t.to(dest_device, non_blocking=False))
            if s13_out is None:
                s13_dtype = s13_t.dtype
                s2_dtype = s2_t.dtype
                if is_cpu_dest:
                    s13_out = torch.empty(
                        (N, *s13_t.shape[1:]),
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                    s2_out = torch.empty(
                        (N, *s2_t.shape[1:]),
                        dtype=torch.uint8,
                        device="cpu",
                        pin_memory=True,
                    )
                else:
                    s13_out = torch.empty(
                        (N, *s13_t.shape[1:]), dtype=torch.uint8, device=dest_device
                    )
                    s2_out = torch.empty(
                        (N, *s2_t.shape[1:]), dtype=torch.uint8, device=dest_device
                    )
            assert s13_out is not None and s2_out is not None
            s13_out[start:end].copy_(
                s13_t.view(torch.uint8).to(dest_device, non_blocking=False)
            )
            s2_out[start:end].copy_(
                s2_t.view(torch.uint8).to(dest_device, non_blocking=False)
            )
            del w13_t, w2_t, s13_t, s2_t
        torch.cuda.synchronize()
        assert s13_out is not None and s2_out is not None
        return w13_out, w2_out, s13_out.view(s13_dtype), s2_out.view(s2_dtype)

    def _setup_split_kernel(self, layer: RoutedExperts, split_state: dict) -> None:
        from vllm.platforms import current_platform

        E = self.num_experts
        split = split_state["split"]
        H_l = split_state["num_hot"]
        C_l = split_state["num_cold"]
        assert H_l + C_l == E

        # Strict 100% per-expert shard coverage check
        for kind in ("loaded_weights", "loaded_scales"):
            for shard in ("w1", "w3", "w2"):
                got = len(split_state[kind][shard])
                if got != E:
                    raise RuntimeError(
                        f"Incomplete split load on {layer.layer_name} "
                        f"{kind}[{shard}]: loaded {got}/{E} experts."
                    )

        w13_hot = layer.w13_weight
        w2_hot = layer.w2_weight
        s13_hot = layer.w13_weight_scale
        s2_hot = layer.w2_weight_scale
        gpu_dev = w13_hot.device
        cold_owner = layer._cold_owner
        peer_mode = bool(cold_owner and cold_owner.get("peer_mode"))

        assert w13_hot.shape[0] == H_l and w2_hot.shape[0] == H_l
        assert s13_hot.shape[0] == H_l and s2_hot.shape[0] == H_l

        if peer_mode:
            from r69_peer_cold_v2_client import PeerColdBucketV2

            cold_bucket_cls = PeerColdBucketV2
        else:
            cold_bucket_cls = self.cold_bucket_cls
            w13_cold_cpu = cold_owner["w13"]
            w2_cold_cpu = cold_owner["w2"]
            s13_cold_raw = cold_owner.pop("s13_raw")
            s2_cold_raw = cold_owner.pop("s2_raw")
            assert w13_cold_cpu.shape[0] == C_l and w2_cold_cpu.shape[0] == C_l
            assert s13_cold_raw.shape[0] == C_l and s2_cold_raw.shape[0] == C_l

            # 1. Convert cold bucket in 16-expert tiles into pinned CPU storage (weights + scales)
            _, _, s13_cold_proc, s2_cold_proc = self._convert_mxfp4_tiled(
                layer,
                w13_cold_cpu,
                w2_cold_cpu,
                s13_cold_raw,
                s2_cold_raw,
                dest_device=torch.device("cpu"),
                gpu_device=gpu_dev,
                tile=16,
            )
            del s13_cold_raw, s2_cold_raw
            cold_owner["s13_proc"] = s13_cold_proc
            cold_owner["s2_proc"] = s2_cold_proc
            cold_owner["w13_uva"] = current_platform.get_accelerator_view_from_cpu_tensor(
                w13_cold_cpu
            )
            cold_owner["w2_uva"] = current_platform.get_accelerator_view_from_cpu_tensor(
                w2_cold_cpu
            )
            cold_owner["s13_uva"] = current_platform.get_accelerator_view_from_cpu_tensor(
                s13_cold_proc
            )
            cold_owner["s2_uva"] = current_platform.get_accelerator_view_from_cpu_tensor(
                s2_cold_proc
            )

        # 2. Convert hot bucket in 16-expert tiles into [H_l] GPU parameters (no cold scales in HBM!)
        w13_hot_proc, w2_hot_proc, s13_hot_proc, s2_hot_proc = (
            self._convert_mxfp4_tiled(
                layer,
                w13_hot.data,
                w2_hot.data,
                s13_hot.data,
                s2_hot.data,
                dest_device=gpu_dev,
                gpu_device=gpu_dev,
                tile=16,
            )
        )
        replace_parameter(layer, "w13_weight", w13_hot_proc)
        replace_parameter(layer, "w2_weight", w2_hot_proc)
        replace_parameter(layer, "w13_weight_scale", s13_hot_proc)
        replace_parameter(layer, "w2_weight_scale", s2_hot_proc)

        # 3. Build kernel and attach split-bucket with cold_bucket_cls seam
        self._build_moe_kernel(layer)
        assert self.moe_kernel is not None
        self.moe_kernel.fused_experts.attach_expert_split(
            split=split,
            orig_to_slot_gpu=layer._expert_orig_to_slot,
            cold_owner=cold_owner,
            cold_bucket_cls=cold_bucket_cls,
            layer_name=layer.layer_name,
        )

    def process_weights_after_loading(self, layer: RoutedExperts) -> None:
        if self.mxfp4_backend == Mxfp4MoeBackend.NONE:
            return

        split_state = getattr(layer, "_expert_split_state", None)
        if is_weights_pre_processed():
            if split_state is not None:
                raise RuntimeError(
                    "Expert split is not yet supported with pre-processed / "
                    "IPC weight caches."
                )
            if self.mxfp4_backend != Mxfp4MoeBackend.FLASHINFER_TRTLLM_MXFP4_MXFP8:
                raise RuntimeError(
                    "pre-processed weights require FLASHINFER_TRTLLM_MXFP4_MXFP8 "
                    f"moe backend, got {self.mxfp4_backend}"
                )
            self._build_moe_kernel(layer)
            return

        if split_state is not None:
            self._setup_split_kernel(layer, split_state)
            return

        w13 = layer.w13_weight
        w2 = layer.w2_weight
        w13_scale = layer.w13_weight_scale
        w2_scale = layer.w2_weight_scale
        w13_bias = getattr(layer, "w13_bias", None)
        w2_bias = getattr(layer, "w2_bias", None)

        self._setup_kernel(layer, w13, w2, w13_scale, w2_scale, w13_bias, w2_bias)""",
            ),
        ],
    )

    # 8. vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py
    patch_file(
        root,
        "vllm/model_executor/layers/fused_moe/experts/trtllm_mxfp4_moe.py",
        [
            (
                """        # Each launch permutes into its own buffer, so a chunked call finalizes.
        moe_config.limit_deferred_moe_finalize(
            self._max_supported_tokens(self.topk, moe_config.num_experts)
        )""",
                """        # Each launch permutes into its own buffer, so a chunked call finalizes.
        moe_config.limit_deferred_moe_finalize(
            self._max_supported_tokens(self.topk, moe_config.num_experts)
        )
        self._expert_split: dict | None = None

    def attach_expert_split(
        self,
        *,
        split,
        orig_to_slot_gpu: torch.Tensor,
        cold_owner: dict[str, torch.Tensor],
        cold_bucket_cls,
        layer_name: str = "",
    ) -> None:
        num_hot = split.num_hot
        num_cold = split.num_cold
        num_total = num_hot + num_cold
        assert self.w1_scale is not None and self.w2_scale is not None
        assert self.w1_scale.shape[0] == num_hot, (
            f"Expected compact hot w1_scale len {num_hot}, got {self.w1_scale.shape}"
        )
        assert self.w2_scale.shape[0] == num_hot, (
            f"Expected compact hot w2_scale len {num_hot}, got {self.w2_scale.shape}"
        )
        peer_mode = bool(cold_owner and cold_owner.get("peer_mode"))
        if not peer_mode:
            assert cold_owner["w13_uva"].shape[0] == num_cold
            assert cold_owner["w2_uva"].shape[0] == num_cold
            assert cold_owner["s13_uva"].shape[0] == num_cold
            assert cold_owner["s2_uva"].shape[0] == num_cold

        hot_idx = torch.tensor(
            split.hot_expert_ids, dtype=torch.long, device=self.w1_scale.device
        )
        cold_idx = torch.tensor(
            split.cold_expert_ids, dtype=torch.long, device=self.w1_scale.device
        )

        def _permute_split_opt(t: torch.Tensor | None):
            if t is None:
                return None, None
            assert t.shape[0] == num_total, (
                f"Expected per-expert tensor of len {num_total}, got {t.shape}"
            )
            return t.index_select(0, hot_idx).contiguous(), t.index_select(
                0, cold_idx
            ).contiguous()

        a_h, a_c = _permute_split_opt(self.gemm1_alpha)
        b_h, b_c = _permute_split_opt(self.gemm1_beta)
        c_h, c_c = _permute_split_opt(self.gemm1_clamp_limit)
        wb1_h, wb1_c = _permute_split_opt(self.w1_bias)
        wb2_h, wb2_c = _permute_split_opt(self.w2_bias)

        cold_bucket = cold_bucket_cls(
            layer_name=layer_name,
            num_hot=num_hot,
            num_cold=num_cold,
            owner=cold_owner,
            w1_cold=None if peer_mode else cold_owner["w13_uva"],
            w2_cold=None if peer_mode else cold_owner["w2_uva"],
            w1_scale_cold=None if peer_mode else cold_owner["s13_uva"],
            w2_scale_cold=None if peer_mode else cold_owner["s2_uva"],
            w1_bias_cold=wb1_c,
            w2_bias_cold=wb2_c,
            alpha_cold=a_c,
            beta_cold=b_c,
            clamp_cold=c_c,
        )

        self._expert_split = {
            "layer_name": layer_name,
            "num_hot": num_hot,
            "num_cold": num_cold,
            "peer_mode": peer_mode,
            "lut": orig_to_slot_gpu,
            "cold_bucket": cold_bucket,
            "w1_scale_hot": self.w1_scale,
            "w2_scale_hot": self.w2_scale,
            "alpha_hot": a_h,
            "beta_hot": b_h,
            "clamp_hot": c_h,
            "w1_bias_hot": wb1_h,
            "w2_bias_hot": wb2_h,
        }""",
            ),
            (
                """        # The workspaces for this implementation are managed by flashinfer.
        workspace1 = (0,)
        workspace2 = (0,)
        output = (M, self.hidden_dim_unpadded)
        return (workspace1, workspace2, output)""",
                """        # The workspaces for this implementation are managed by flashinfer.
        # When UVA expert split is active, reserve workspace2 for cold partial sum.
        # Peer GPU mode scatter-adds directly into output (workspace2=(0,)).
        workspace1 = (0,)
        need_ws2 = self._expert_split is not None and not self._expert_split.get(
            "peer_mode", False
        )
        workspace2 = (M, self.hidden_dim_unpadded) if need_ws2 else (0,)
        output = (M, self.hidden_dim_unpadded)
        return (workspace1, workspace2, output)""",
            ),
            (
                """        local_expert_offset: int,
        topk: int,
    ) -> UnfinalizedMoEOutput | None:
        \"\"\"Finalize into `output`, or stop after GEMM2 when it is None.\"\"\"
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        flashinfer_output = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale,
            gemm1_bias=self.w1_bias,
            gemm1_alpha=self.gemm1_alpha,
            gemm1_beta=self.gemm1_beta,
            gemm1_clamp_limit=self.gemm1_clamp_limit,
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale,
            gemm2_bias=self.w2_bias,""",
                """        local_expert_offset: int,
        topk: int,
        *,
        w1_scale: torch.Tensor | None = None,
        w2_scale: torch.Tensor | None = None,
        w1_bias: torch.Tensor | None = None,
        w2_bias: torch.Tensor | None = None,
        gemm1_alpha: torch.Tensor | None = None,
        gemm1_beta: torch.Tensor | None = None,
        gemm1_clamp_limit: torch.Tensor | None = None,
    ) -> UnfinalizedMoEOutput | None:
        \"\"\"Finalize into `output`, or stop after GEMM2 when it is None.\"\"\"
        from flashinfer import trtllm_fp4_block_scale_routed_moe

        flashinfer_output = trtllm_fp4_block_scale_routed_moe(
            topk_ids=(topk_ids, topk_weights),
            routing_bias=None,
            hidden_states=x_quant,
            hidden_states_scale=x_scale,
            gemm1_weights=w1,
            gemm1_weights_scale=self.w1_scale if w1_scale is None else w1_scale,
            gemm1_bias=self.w1_bias if w1_bias is None else w1_bias,
            gemm1_alpha=self.gemm1_alpha if gemm1_alpha is None else gemm1_alpha,
            gemm1_beta=self.gemm1_beta if gemm1_beta is None else gemm1_beta,
            gemm1_clamp_limit=(
                self.gemm1_clamp_limit
                if gemm1_clamp_limit is None
                else gemm1_clamp_limit
            ),
            gemm2_weights=w2,
            gemm2_weights_scale=self.w2_scale if w2_scale is None else w2_scale,
            gemm2_bias=self.w2_bias if w2_bias is None else w2_bias,""",
            ),
            (
                """        unfinalized: UnfinalizedMoEOutput | None = None
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            unfinalized = self._invoke_kernel(
                None if defer or hooked else output[start:end],
                x_quant[start:end],
                None if x_scale is None else x_scale[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                w1,
                w2,
                activation,
                global_num_experts,
                local_num_experts,
                local_expert_offset,
                topk,
            )
            if hooked:
                assert unfinalized is not None
                unfinalized.topk_ids = topk_ids[start:end]
                self._run_post_gemm2_hook(unfinalized, output[start:end])

        return None if hooked else unfinalized""",
                """        split = self._expert_split
        if split is not None:
            if defer or hooked:
                raise RuntimeError(
                    "Expert split requires finalized execution (defer/post-GEMM2 "
                    f"hooks unsupported on {split['layer_name']})."
                )
            lut = split["lut"]
            # Preserve negative (-1) padding expert IDs explicitly
            remapped_ids = torch.where(
                topk_ids < 0, topk_ids, lut[topk_ids.clamp(min=0)]
            )
            H_l = split["num_hot"]
            cold_bucket = split["cold_bucket"]
            peer_mode = split.get("peer_mode", False)
            if not peer_mode:
                assert workspace2.shape[0] >= M and workspace2.shape[1] == output.shape[1]

            for chunk_idx, start in enumerate(range(0, M, chunk_size)):
                end = min(start + chunk_size, M)
                xq = x_quant[start:end]
                xs = None if x_scale is None else x_scale[start:end]
                rids = remapped_ids[start:end]
                tw = topk_weights[start:end]
                out_slice = output[start:end]
                cold_slice = workspace2 if peer_mode else workspace2[start:end]

                # Phase 1: begin cold bucket (no-op for UVA; publishes for peer GPU)
                ticket = cold_bucket.begin(xq, xs, rids, tw, chunk_idx=chunk_idx)

                # Hot bucket (HBM) -> out_slice
                self._invoke_kernel(
                    out_slice,
                    xq,
                    xs,
                    rids,
                    tw,
                    w1,
                    w2,
                    activation,
                    global_num_experts,
                    H_l,
                    0,
                    topk,
                    w1_scale=split["w1_scale_hot"],
                    w2_scale=split["w2_scale_hot"],
                    w1_bias=split["w1_bias_hot"],
                    w2_bias=split["w2_bias_hot"],
                    gemm1_alpha=split["alpha_hot"],
                    gemm1_beta=split["beta_hot"],
                    gemm1_clamp_limit=split["clamp_hot"],
                )

                # Phase 2: finish cold bucket & accumulate into out_slice
                cold_bucket.finish(
                    ticket,
                    out_slice,
                    cold_slice,
                    xq,
                    xs,
                    rids,
                    tw,
                    activation,
                    global_num_experts,
                    topk,
                    self._invoke_kernel,
                )
            return None

        unfinalized: UnfinalizedMoEOutput | None = None
        for start in range(0, M, chunk_size):
            end = min(start + chunk_size, M)
            unfinalized = self._invoke_kernel(
                None if defer or hooked else output[start:end],
                x_quant[start:end],
                None if x_scale is None else x_scale[start:end],
                topk_ids[start:end],
                topk_weights[start:end],
                w1,
                w2,
                activation,
                global_num_experts,
                local_num_experts,
                local_expert_offset,
                topk,
            )
            if hooked:
                assert unfinalized is not None
                unfinalized.topk_ids = topk_ids[start:end]
                self._run_post_gemm2_hook(unfinalized, output[start:end])

        return None if hooked else unfinalized""",
            ),
        ],
    )

    print("ALL 8 E2 v2 OVERLAY FILES PATCHED SUCCESSFULLY", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
