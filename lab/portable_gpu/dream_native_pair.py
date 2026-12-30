"""One real CPU application of a frozen shape policy, against two stock paths."""

import ctypes as C
import json
import os
import sys
import time
from contextlib import closing
from pathlib import Path
from statistics import median

from ironmule._experience_store import encode, sha

from . import dream_native_adapt as adapt
from . import dream_native_profile as trace

need = trace.need
SEEDS = tuple(range(70300, 70306))
FACTS = (1, 3, 5, 1, 3, 5)
ORDERS = ("ABX", "BAX")


def blocks():
    rows = []
    for j, seed in enumerate(SEEDS):
        for lead in (j % 2, 1 - j % 2):
            for i in ((lead + j // 2) % 2, 1 - (lead + j // 2) % 2):
                rows.append((seed, lead, ORDERS[i]))
    return rows


def tasks(seed):
    waves = trace.prompts._workload(seed)[1]
    pool = waves[0] + waves[1]
    return (pool[16], pool[3 * FACTS[SEEDS.index(seed)] + 2])


def plan(profile, screen, forecast, validation):
    result = adapt.evaluate(screen, forecast, validation)
    need(result["next"] == "cpu_pair", "no eligible native policy")
    stats = adapt.tiles.diagnose(profile)["stats"]
    estimates = {}
    dispatch = {}
    count = {}
    for size in (55, 26):
        aligned = str(size - size % 4)
        width = result["decision"][aligned]
        dispatch[str(size)] = width
        samples = [r for r in stats if r["size"] == size]
        counts = [
            sum(
                c
                for op, d, k, m, n, f, c, _ in row["nodes"]
                if (op, d, k, m, n, f) == ("MUL_MAT", "q4_K", 1024, 3584, size, 0)
            )
            for row in profile["rows"]
            if row["size"] == size
        ]
        need(len(set(counts)) == 1 and counts[0] > 0, "repeated shape")
        count[str(size)] = counts[0] * 8 if width else 0
        # Amdahl estimate for the first call only. Includes untargeted tail work
        # in the operator share, so this is deliberately tested for optimism.
        gain = (
            1 - median(result["stats"][str(width)][aligned]["ratios"]) if width else 0
        )
        estimates[str(size)] = 1 - gain * median(r["target_share"] for r in samples)
    return {
        "selection": sha(encode(result)),
        "dispatch": dispatch,
        "calls": count,
        "predicted_call_ratios": estimates,
        "blocks": [list(b) for b in blocks()],
        "seeds": list(SEEDS),
        "facts": list(FACTS),
        "repetitions": 1,
        "control_length": 149,
        **trace.DENY,
    }


def _pair(engine, lib, inputs, lead, arm, design):
    engine._clear()
    answers = [[], []]
    stamps = [[], []]
    hits = [0, 0]
    start = time.monotonic_ns()
    for i in (lead, 1 - lead):
        tokens = inputs[i]
        if lib:
            lib.im_tile(design["dispatch"][str(len(tokens))] if arm == "B" else 0)
        t = time.monotonic_ns() - start
        pick = engine._prefill(tokens, i)
        stamps[i].append([t, time.monotonic_ns() - start])
        answers[i].append(int(pick))
        if lib:
            hits[i] = int(lib.im_hits())
    if lib:
        lib.im_tile(0)
    for _ in range(31):
        ids = [i for i in range(2) if not engine.eog(answers[i][-1])]
        if not ids:
            break
        rows = [
            (answers[i][-1], len(inputs[i]) + len(answers[i]) - 1, i, True) for i in ids
        ]
        t = time.monotonic_ns() - start
        picks = engine._decode(rows)
        end = time.monotonic_ns() - start
        for i, v in zip(ids, picks, strict=True):
            stamps[i].append([t, end])
            answers[i].append(int(v))
    elapsed = time.monotonic_ns() - start
    return {
        "arm": arm,
        "ns": elapsed,
        "calls": stamps,
        "tokens": answers,
        "hits": hits,
        "decode_hits": int(lib.im_hits()) if lib else 0,
    }


def collect(model, pin, design, *, reference):
    header = trace.cpu(model, pin)
    from ironmule.gguf_tokenizer import GgufTokenizer

    need(reference == (pin == trace.build.LIBS["ggml-cpu"]), "unexpected control")
    lib = (
        None
        if reference
        else adapt.panel.switch(
            C.CDLL(str(Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"))
        )
    )
    with closing(GgufTokenizer(str(model))) as tok, trace.context(model) as e:
        trace.check(e)
        negative = trace.render(tok, trace.prompts._workload(70399)[0][0][0])
        need(len(negative) == 149, "negative control length")
        e._clear()
        if lib:
            lib.im_tile(max(design["dispatch"].values()))
        sentinel = int(e._prefill(negative, 0))
        need(not lib or not lib.im_hits(), "negative control hits")
        rows = []
        for seed, lead, order in (
            [(s, 0, "R") for s in SEEDS] if reference else blocks()
        ):
            inputs = [trace.render(tok, t) for t in tasks(seed)]
            need(list(map(len, inputs)) == [55, 26], "shape")
            runs = [_pair(e, lib, inputs, lead, arm, design) for arm in order]
            rows.append(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "prompts": [sha(encode(x)) for x in inputs],
                    "runs": runs,
                }
            )
        trace.check(e)
    need(trace.cpu(model, pin) == header, "runtime drift")
    return {
        **header,
        "plan": sha(encode(design)),
        "rows": rows,
        "negative_pick": sentinel,
    }


if __name__ == "__main__":
    model, lib_pin, plan_path, kind = sys.argv[1:]
    need(kind in ("reference", "candidate"), "mode")
    print(
        encode(
            collect(
                Path(model),
                lib_pin,
                json.loads(Path(plan_path).read_bytes()),
                reference=kind == "reference",
            )
        ).decode()
    )
