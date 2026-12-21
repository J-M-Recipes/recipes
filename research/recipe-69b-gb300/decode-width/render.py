"""Render an opt-in research overlay. No vLLM imports, install, or service changes."""
import argparse
import hashlib
from pathlib import Path


PIN = "124544149d2b97548cbac09ded95dbe51da9255f"
RUNNER = "vllm/v1/worker/gpu/model_runner.py"
MHC = "vllm/models/deepseek_v41/nvidia/ops/mhc.py"
HELPER = "vllm/v1/worker/gpu/jm_width.py"
TAPPED = "80505da07dd88c3336f75db838dd94a291f07bef5f1f6ab85de0946d560b46f3"
EXPECTED = {
    RUNNER:
        "e82e4b451b30d521818e6f46c7dc418af4c1223fc2c768277698123c2022f447",
    MHC:
        "3c91a10e67f57c7d45590167f961cbe3adcf0c5a47e8d24fd9e7d3f1923376e8",
    "vllm/model_executor/layers/fused_moe/router/gate_linear.py":
        "12e8230cbd2be664037b2c1a49f414b9aeed11a63086862a6d28cf9ad6adc98c",
    "vllm/model_executor/kernels/linear/cute_dsl/ll_bf16.py":
        "1f73a759b585c648e4c48329f62201706484a1380b0e26eb24c8884475572200",
    "vllm/models/deepseek_v41/attention.py":
        "f0031008241f18e5a688ac35ae77a1d6761bea682c131a33f02079e31ea57ffd",
}


def sha(data):
    return hashlib.sha256(data).hexdigest()


def once(source, old, new):
    if source.count(old) != 1:
        raise ValueError(f"ambiguous or absent anchor: {old}")
    return source.replace(old, new)


def build(src, out):
    if src.resolve() in out.resolve().parents:
        raise ValueError("choose an overlay directory outside the source tree")
    source = {}
    for name, digest in EXPECTED.items():
        data = (src / name).read_bytes()
        if sha(data) != digest:
            raise ValueError(f"expected {PIN}: {name} differs")
        source[name] = data.decode()
    if (src / HELPER).exists():
        raise ValueError("helper already present")

    load = "            log_layer_backends(self.model, self.vllm_config.model_config)"
    runner = once(source[RUNNER], load, load + """
            from vllm.v1.worker.gpu import jm_width
            jm_width.install(self)""")
    guard = "        shard_metadata = None\n        global_input_batch = input_batch"
    runner = once(runner, guard, """        if self.batch_sharder is not None or input_batch.num_reqs != 1:
            raise ValueError("Recipe 69b: expected one unsharded request")
""" + guard)
    runner = once(
        runner,
        "            logits = self.model_state.compute_sample_logits(sample_hidden_states)",
        """            from vllm.v1.worker.gpu import jm_width
            logits = jm_width.sample_logits(self, input_batch, sample_hidden_states)""",
    )
    # Do not let the auxiliary read change eligibility of the target path.
    mhc = once(source[MHC],
               "if can_use_mega_mhc(x, residual, pre_mix, norm_weight, capture_aux):",
               "if can_use_mega_mhc(x, residual, pre_mix, norm_weight, False):")
    mhc = once(mhc, "return *outputs, x.new_empty(0, x.shape[1])",
               "return *outputs, (outputs[0].mean(dim=1) if capture_aux else x.new_empty(0, x.shape[1]))")
    if sha(mhc.encode()) != TAPPED:
        raise ValueError("unexpected auxiliary readout")
    files = {RUNNER: runner.encode(), MHC: mhc.encode(),
             HELPER: Path(__file__).with_name("width_ops.py").read_bytes()}
    for name, data in files.items():
        compile(data, name, "exec")  # syntax only, never import or run the overlay
    out.mkdir(parents=True, exist_ok=False)
    for name, data in files.items():
        dest = out / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(data)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path, help=f"pristine vLLM checkout at {PIN}")
    parser.add_argument("out", type=Path, help="new directory outside checkout")
    args = parser.parse_args()
    build(args.src, args.out)
