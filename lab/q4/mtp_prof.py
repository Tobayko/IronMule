"""Q4 session 25: where the MTP drafter's host time goes, per phase, without changing the product code.

Wraps MtpDrafter.process / draft / settle / _process and the llama.cpp calls the drafter makes (llama_process,
llama_get/set_embeddings_nextn_rows, llama_get_sampled_token_ith, llama_batch_ext_*), then runs lab/pk1/engine_bench.py
with the given arguments. At exit: calls, total and mean ms of each, to stderr.

  python lab/q4/mtp_prof.py --gguf G --seq-ctx 1024 --widths 32 --repeats 2     (with the MTP environment)
"""
from __future__ import annotations

import atexit
import collections
import runpy
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from ironmule import mtp  # noqa: E402

TIMES: dict[str, list[float]] = collections.defaultdict(lambda: [0, 0.0])


def timed(name, fn):
    def wrap(*a, **k):
        t = time.perf_counter()
        try:
            return fn(*a, **k)
        finally:
            rec = TIMES[name]
            rec[0] += 1
            rec[1] += time.perf_counter() - t
    return wrap


for meth in ("process", "draft", "settle", "_process", "flush", "release"):
    if hasattr(mtp.MtpDrafter, meth):
        setattr(mtp.MtpDrafter, meth, timed(f"MtpDrafter.{meth}", getattr(mtp.MtpDrafter, meth)))

_init = mtp.MtpDrafter.__init__


def init(self, *a, **k):
    _init(self, *a, **k)

    class Wrapped:  # the drafter's view of the bindings, with the calls it makes timed
        def __init__(self, inner):
            self._inner = inner

        def __getattr__(self, name):
            v = getattr(self._inner, name)
            if callable(v) and name.startswith("llama_"):
                v = timed(f"L.{name}", v)
                setattr(self, name, v)
            return v

    self.L = Wrapped(self.L)


mtp.MtpDrafter.__init__ = init


@atexit.register
def report() -> None:
    print("mtp_prof: name calls total_ms mean_ms", file=sys.stderr)
    for name, (n, s) in sorted(TIMES.items(), key=lambda kv: -kv[1][1]):
        print(f"mtp_prof: {name} {n} {s * 1e3:.1f} {s * 1e3 / max(n, 1):.3f}", file=sys.stderr)


sys.argv = [str(ROOT / "lab" / "pk1" / "engine_bench.py")] + sys.argv[1:]
runpy.run_path(sys.argv[0], run_name="__main__")
