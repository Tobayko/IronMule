"""Cross prior and current projection changes in a fixed, full excerpt wave."""

import resource
import sys
from unittest.mock import patch

from ironmule._experience_store import encode

from . import dream_head108_worker as parent
from .dream_match import need

base = parent.base
CASES = ((10911, 55, 7, 16), (10913, 57, 7, 16))


def schedule(stage, case):
    if stage == "stock":
        return [("00", "stock")]
    if stage == "checked":
        return [("11", "verify")]
    if stage == "exact":
        return [("00", "A"), ("10", "B"), ("01", "B"), ("11", "B")]
    need(stage == "timed", "unknown stage")
    masks = ["10", "01", "11"]
    if case[0] == 10913:
        masks.reverse()
    return [
        (mask, arm)
        for order, group in (
            (("A", "B", "AA"), masks),
            (("B", "A", "AA"), reversed(masks)),
        )
        for mask in group
        for arm in order
    ]


def inputs(tok, case):
    extra = {7: {8: 34, 9: 48, 13: case[1], 15: case[1]}}
    with patch.object(parent, "EXTRA", extra):
        return parent.inputs(tok, case)


class Policy:
    """Map the five enabled projection visits into previous, target and follow-up."""

    def __init__(self, lib, mask):
        self.open = lib.im107_open
        self.im107_close = lib.im107_close
        self.route = [int(mask[0])] * 3 + [int(mask[1]), 0]
        self.count = 0

    def im107_open(self, mode, width):
        i = self.count
        need(i < 5 and width == (7 if i == 4 else 2), "unexpected projection")
        self.count += 1
        # Always compare all eligible paths in the separate sanitizer pass.
        return self.open(4 if mode == 2 and not self.route[i] else mode, width)


def run(binary, stage):
    model, identity = base.setup(binary)
    if stage == "stock":
        need(binary == base.build.LIBS["ggml-cpu"], "wrong control")
    lib = None if stage == "stock" else parent.head.control()
    records = []
    table = []
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320 and not e._moe_ordered and e.settings["flash_attn"],
            "backend mismatch",
        )
        e.prefill_batch = True
        for test in CASES:
            ids = inputs(tok, test)
            table.append(base.prior.panel.receipt(ids))
            for mask, arm in schedule(stage, test):
                gate = Policy(lib, mask) if lib is not None else None
                row = parent.wave(e, ids, test, arm, gate, stage != "timed")
                need(gate is None or gate.count == 5, "missed projection")
                records.append({**row, "mask": mask})
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    return {
        "identity": identity,
        "stage": stage,
        "inputs": table,
        "records": records,
        "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
    }


if __name__ == "__main__":
    print(encode(run(sys.argv[1], sys.argv[2])).decode())
