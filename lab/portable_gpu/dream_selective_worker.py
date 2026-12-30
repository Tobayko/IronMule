"""One CPU-only reference or blinded crossed application of frozen routes."""

import ctypes as C
import json
import os
import sys
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_selective as trial

native = trial.native
need = trial.need


def collect(model, pin, plan, reference):
    trace = native.trace
    header = trace.cpu(model, pin)
    need(reference == (pin == native.build.LIBS["ggml-cpu"]), "unexpected reference")
    from ironmule.gguf_tokenizer import GgufTokenizer

    impl = (
        None
        if reference
        else native.adapt.panel.switch(
            C.CDLL(str(Path(os.environ["LLAMA_CPP_LIB_PATH"]) / "libggml-cpu.so.1"))
        )
    )
    with closing(GgufTokenizer(str(model))) as tok, trace.context(model) as e:
        trace.check(e)
        negative = trace.render(tok, trace.prompts._workload(71199)[0][0][0])
        need(len(negative) == 149, "negative control")

        def sentinel():
            e._clear()
            if impl:
                impl.im_tile(max(plan["dispatch"].values()))
            token = e._prefill(negative, 0)
            need(not impl or not impl.im_hits(), "negative hits")
            return int(token)

        before = sentinel()
        rows = []
        for seed, lead, order in trial.schedule(reference):
            ids = [trace.render(tok, t) for t in trial.tasks(seed)]
            need(list(map(len, ids)) == [55, 26], "shape")
            runs = []
            for arm in order:
                route = trial.route(plan, arm)
                data = native.pair._pair(
                    e, impl, ids, lead, "B" if arm in trial.POLICY else arm, route
                )
                runs.append({**data, "arm": arm})
            rows.append(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "prompts": [sha(encode(x)) for x in ids],
                    "runs": runs,
                }
            )
        after = sentinel()
        trace.check(e)
    need(before == after and header == trace.cpu(model, pin), "runtime drift")
    return {
        **header,
        "plan": sha(encode(plan)),
        "rows": rows,
        "negative": [before, after],
    }


if __name__ == "__main__":
    model, pin, path, kind = sys.argv[1:]
    need(kind in ("reference", "candidate"), "mode")
    print(
        encode(
            collect(
                Path(model),
                pin,
                json.loads(Path(path).read_bytes()),
                kind == "reference",
            )
        ).decode()
    )
