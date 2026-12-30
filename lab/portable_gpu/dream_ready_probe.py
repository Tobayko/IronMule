"""Preflight in a fresh pinned CPU process. Never listen or launch a service."""

import json
import sys
from contextlib import closing
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_ready as p
from . import dream_wave_worker as prev


def collect(model, design):
    digest = p.trace.build.LIBS["ggml-cpu"]
    header = p.trace.cpu(model, digest)
    from ironmule.ggml_engine import GgmlEngine, Job
    from ironmule.gguf_tokenizer import GgufTokenizer

    answers = []
    with (
        closing(GgufTokenizer(str(model))) as tok,
        closing(
            GgmlEngine(
                str(model),
                seqs=16,
                seq_ctx=1024,
                threads=2,
                speculate=False,
                kv_unified=False,
                flash_attn=True,
            )
        ) as e,
    ):
        prev.check(e)

        def request(task, key):
            job = Job(p.render(tok, task), task.limit)
            result = e.run([job], admit=None)
            prev.check(e)
            p.need(
                result == [job]
                and not job.reused
                and 0 < job.first_ns <= job.finished_ns,
                "preflight",
            )
            answers.append([task.key, key, job.tokens, job.reason])
            return job.tokens, job.reason

        gate = p.choose(tok, request)
    p.need(p.trace.cpu(model, digest) == header, "drift")
    return {**header, "plan": sha(encode(design)), "answers": answers, "gate": gate}


if __name__ == "__main__":
    print(
        encode(
            collect(Path(sys.argv[1]), json.loads(Path(sys.argv[2]).read_bytes()))
        ).decode()
    )
