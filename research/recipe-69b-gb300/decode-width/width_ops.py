"""Recipe 69b reference arithmetic. Explicit opt-in in a disposable test tree only."""
import re

import torch


INDEX = (2, 8, 14, 20, 24, 28, 32, 36)
KV = (2, 8, 14, 20)


def project_rows(project, x, columns, dtype):
    """Preserve row order, consume each output before scratch can be reused."""
    if x.shape != (6, 5120) or x.dtype != torch.bfloat16 or not x.is_contiguous():
        raise ValueError("expected six contiguous BF16 input rows of width 5120")
    result = torch.empty((6, columns), dtype=dtype, device=x.device)
    for i in range(6):
        part = project(x[i : i + 1])
        if (part.shape != (1, columns) or part.dtype != dtype or part.device != x.device
                or part.untyped_storage().data_ptr() == x.untyped_storage().data_ptr()):
            raise ValueError("unexpected projection shape, dtype, device or input alias")
        result[i : i + 1].copy_(part)
    return result


def _router(gate, gemm):
    original = gate.forward
    weight = gate.weight

    def forward(x):
        if x.shape[0] != 6:
            return original(x)
        if (gate.weight is not weight or torch.compiler.is_compiling()
                or x.device != weight.device or x.data_ptr() % 16):
            raise ValueError("unsupported router path")
        scores = project_rows(lambda row: gemm(row, weight), x, 384, torch.float32)
        return gate._return(scores)

    return forward


def _index(module):
    original = module.forward

    def one(row):
        result, bias = original(row)
        if bias is not None:
            raise ValueError("expected bias-free index weights")
        return result

    def forward(x):
        if x.shape[0] != 6:
            return original(x)
        return project_rows(one, x, 32, torch.bfloat16), None

    return forward


def install(engine):
    """After target load and before draft load / graph capture. Never patch draft layers."""
    from vllm.model_executor.kernels.linear.cute_dsl.ll_bf16 import ll_bf16_gemm
    from vllm.model_executor.layers.fused_moe.router.gate_linear import GateLinear

    spec = engine.speculative_config
    if (spec is None or spec.method != "dspark" or spec.num_speculative_tokens != 5
            or engine.parallel_config.tensor_parallel_size != 1 or engine.use_pp
            or engine.lora_config or not engine.use_aux_hidden_state_outputs
            or getattr(engine, "_jm_width_installed", False)):
        raise ValueError("expected fresh TP1, PP1, DSpark with five proposals and no LoRA")
    seen, replacements = set(), []
    for name, layer in engine.model.named_modules():
        match = re.search(r"(?:^|\.)layers\.(\d+)$", name)
        if not match or type(layer).__name__ != "DeepseekV4DecoderLayer":
            continue
        j = int(match[1])
        gate, attn = layer.ffn.gate, layer.attn
        if (j in seen or not isinstance(gate, GateLinear) or gate.bias is not None
                or gate.prefix != f"language_model.model.layers.{j}.ffn.gate"
                or not gate.allow_ll_bf16_gemm or gate.LL_BF16_MAX_TOKENS < 6
                or gate.out_dtype != torch.float32 or not gate.weight.is_cuda
                or gate.weight.dtype != torch.bfloat16 or gate.weight.shape != (384, 5120)
                or not gate.weight.is_contiguous() or gate.weight.data_ptr() % 16
                or bool(attn.is_index_source) != (j in INDEX)):
            raise ValueError(f"unexpected backbone at layer {j}")
        seen.add(j)
        replacements.append((gate, _router(gate, ll_bf16_gemm)))
        if j in INDEX:
            idx = attn.indexer
            if not (idx.owns_k == attn.is_kv_source == (j in KV)) or idx.use_fp4_kv:
                raise ValueError(f"unexpected index topology at layer {j}")
            module = idx.weights_proj
            replacements.append((module, _index(module)))
    if seen != set(range(40)) or len({id(m) for m, _ in replacements}) != 48:
        raise ValueError("expected 40 separate gates and eight index projections")
    for module, call in replacements:
        module.forward = call
    engine._jm_width_installed = True


def sample_logits(engine, batch, hidden):
    """Called after the existing logits-index gather and before the unchanged sampler."""
    project = engine.model_state.compute_sample_logits
    if not batch.num_draft_tokens:
        return project(hidden)
    if (not engine._jm_width_installed or engine.batch_sharder is not None
            or batch.num_reqs != 1 or batch.num_draft_tokens != 5
            or batch.num_tokens != 6 or batch.num_tokens_after_padding != 6
            or torch.cuda.is_current_stream_capturing()):
        raise ValueError("only unsharded FULL six-row verification is supported")
    return project_rows(project, hidden, 129280, torch.bfloat16)
