"""CPU-only comparison to the reviewed, hash-pinned v4 *training* selector.

Supply training/v4/dsv41_core.py from Brandon Music's LocalSpark at 0aea9051.
No module import from the vendor tree. Run only the one inspected tensor function.
"""

import ast
from pathlib import Path
import hashlib
import random
import sys
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parent))
import w6_tap_snapshot as tap


def compare(path):
    raw = path.read_bytes()
    if (
        hashlib.sha256(raw).hexdigest()
        != "19618892b97112aa40b0d4479de8726e83b319fada009940643de90fc0333c2f"
    ):
        raise ValueError("unreviewed source")
    (node,) = [
        d
        for d in ast.parse(raw).body
        if isinstance(d, ast.FunctionDef) and d.name == "widen_score_sorted_indices"
    ]
    ns = {
        "torch": torch,
        "F": F,
        "__builtins__": {"min": min, "int": int, "ValueError": ValueError},
    }
    exec(
        compile(
            ast.Module(body=[node], type_ignores=[]), "<reviewed-selector>", "exec"
        ),
        ns,
    )
    torch.set_num_threads(2)
    rng = random.Random(4636)
    count = 0
    membership = 0
    different = 0
    with torch.inference_mode():
        for size in [1, 3, 64, 512]:
            lengths = [1, 7, 8, 9, 63, 64, 65, 511, 512, 513, 16367, 1048576] + [
                rng.randrange(1, 8193) for _ in range(52)
            ]
            ranked = []
            mine = []
            for n in lengths:
                slots = [rng.randrange(0, n + 3) for _ in range(size)]
                slots[: min(size, 4)] = [-1, n - 1, n, 0][: min(size, 4)]
                scores = [rng.randrange(32) for _ in slots]
                ranked.append(
                    [p for s, p in sorted(zip(scores, slots), key=lambda x: -x[0])]
                )
                table = tuple((i, 2) for i in range((n + 63) // 64))
                view = tap.View("A", 1, 2, n, 64, table)
                mine.append(tap.capture(view, n - 1, slots, scores).slots)
            ref = ns["widen_score_sorted_indices"](
                torch.tensor(ranked), torch.tensor(lengths), width=8, cap=512
            )
            for a, b in zip(mine, ref.tolist(), strict=True):
                count += 1
                membership += set(a) != set(b)
                different += list(a) != b
    print(
        dict(
            rows=count,
            positions=count * 512,
            changed_membership=membership,
            changed_order_or_values=different,
        )
    )
    if membership or different:
        raise ValueError("not identical")


if __name__ == "__main__":
    compare(Path(sys.argv[1]))
