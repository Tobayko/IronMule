"""Measure packed llama_batch construction on the host. No model loads or native decode calls."""

from __future__ import annotations

import argparse
import json
from statistics import median
from time import perf_counter_ns

from ironmule.ggml_batch import PromptBatch
from ironmule.ggml_engine import Job, bindings


def measure(width, pairs, library):
    group = [(s, Job(list(range(36 if s < width // 2 else 444)), 32), 0) for s in range(width)]
    capacity = 8192
    batch = library.llama_batch_init(capacity, 0, width)
    try:
        writer = PromptBatch.create(type(batch), capacity)
        if writer is None:
            raise RuntimeError("The installed llama_batch layout is unsupported")

        def scalar():
            rows = [(job.ids[i], i, seq, i == len(job.ids) - 1)
                    for seq, job, keep in group for i in range(keep, len(job.ids))]
            batch.n_tokens = len(rows)
            for i, (token, pos, seq, logits) in enumerate(rows):
                batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.logits[i] = token, pos, 1, int(logits)
                batch.seq_id[i][0] = seq
            return batch, [i for i, row in enumerate(rows) if row[3]]

        def bulk():
            return writer.fill(group)

        def snapshot(data):
            b, outputs = data
            return (outputs, [(b.token[i], b.pos[i], b.n_seq_id[i], b.seq_id[i][0], b.logits[i])
                              for i in range(b.n_tokens)])

        expected = snapshot(scalar())
        samples = {"scalar": [], "bulk": []}
        for n in range(pairs):
            for method in ((scalar, bulk) if n % 2 else (bulk, scalar)):
                start = perf_counter_ns()
                data = method()
                samples[method.__name__].append((perf_counter_ns() - start) / 1e6)
                if snapshot(data) != expected:
                    raise ValueError(f"{method.__name__} changed rows at width {width}, pair {n + 1}")
        return {"width": width, "rows": len(expected[1]), "pairs": pairs, "equal_rows": True,
                "median_ms": {name: median(values) for name, values in samples.items()}, "samples_ms": samples}
    finally:
        library.llama_batch_free(batch)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pairs", type=int, default=15)
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    library = bindings()
    print(json.dumps({"scope": "host_batch_construction", "results": [measure(w, args.pairs, library) for w in (8, 32)]}))


if __name__ == "__main__":
    main()
