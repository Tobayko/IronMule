"""Fresh, unchanged CPU controls. No model or dispatch mutation."""

import json
import resource
import sys
import time
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_noise as plan

trace = plan.trace
need = plan.need


class Meter:
    """Observe the leading prefill. Measure counter overhead inside the outer clock."""

    def __init__(self, engine):
        self.engine = engine
        self.sample = None
        self._clear = engine._clear
        self._decode = engine._decode
        self.eog = engine.eog

    def _prefill(self, ids, seq):
        if self.sample is not None:
            return self.engine._prefill(ids, seq)
        before = resource.getrusage(resource.RUSAGE_SELF)
        cpu = time.process_time_ns()
        start = time.monotonic_ns()
        value = self.engine._prefill(ids, seq)
        elapsed = time.monotonic_ns() - start
        used = time.process_time_ns() - cpu
        after = resource.getrusage(resource.RUSAGE_SELF)
        self.sample = {
            "duration_ns": elapsed,
            "process_ns": used,
            **{
                name: getattr(after, name) - getattr(before, name)
                for name in ("ru_nivcsw", "ru_nvcsw", "ru_minflt", "ru_majflt")
            },
        }
        return value


def collect(model, design):
    from ironmule.gguf_tokenizer import GgufTokenizer

    pin = trace.build.LIBS["ggml-cpu"]
    header = trace.cpu(model, pin)
    rows = []
    with closing(GgufTokenizer(str(model))) as tok, trace.context(model) as e:
        trace.check(e)
        negative = trace.render(tok, trace.prompts._workload(72999)[0][0][0])
        need(len(negative) == 149, "sentinel")
        e._clear()
        sentinel = int(e._prefill(negative, 0))
        for seed, lead, order in plan.schedule():
            tasks = plan.tasks(seed)
            ids = [trace.render(tok, t) for t in tasks]
            need(
                [len(x) for x in ids] == [55, 26]
                and sha(encode([t.prompt for t in tasks]))
                == design["prompts"][str(seed)],
                "inputs",
            )
            runs = []
            for arm in order:
                worker = e if arm == "D" else Meter(e)
                pair = plan.trial.native.pair._pair(worker, None, ids, lead, arm, {})
                need(pair["ns"] <= design["slot_ns"], "budget")
                runs.append({**pair, "meter": None if arm == "D" else worker.sample})
            rows.append(
                {
                    "seed": seed,
                    "lead": lead,
                    "order": order,
                    "runs": runs,
                    "prompts": [sha(encode(x)) for x in ids],
                }
            )
        e._clear()
        end = int(e._prefill(negative, 0))
        trace.check(e)
    need(sentinel == end and trace.cpu(model, pin) == header, "drift")
    return {
        **header,
        "negative": [sentinel, end],
        "rows": rows,
        "plan": sha(encode(design)),
    }


if __name__ == "__main__":
    path, design = sys.argv[1:]
    print(encode(collect(Path(path), json.loads(Path(design).read_bytes()))).decode())
