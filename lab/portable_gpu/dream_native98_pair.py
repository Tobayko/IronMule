"""Experimental, process-local prefix split. A native failure poisons the trial."""

from contextlib import contextmanager
from time import monotonic_ns

from ironmule._experience_store import encode, sha

from . import dream_native98_plan as plan

need = plan.need


def read(batch):
    n = batch.n_tokens
    need(
        0 < n <= 110
        and all(batch.n_seq_id[i] == 1 and batch.logits[i] in (0, 1) for i in range(n)),
        "unsupported native layout",
    )
    return [
        [batch.token[i], batch.pos[i], batch.seq_id[i][0], bool(batch.logits[i])]
        for i in range(n)
    ]


def write(batch, rows):
    need(0 < len(rows) <= 110, "scratch overflow")
    batch.n_tokens = len(rows)
    for i, (token, pos, slot, logits) in enumerate(rows):
        batch.token[i], batch.pos[i], batch.n_seq_id[i], batch.logits[i] = (
            token,
            pos,
            1,
            int(logits),
        )
        batch.seq_id[i][0] = slot
    return [i for i, r in enumerate(rows) if r[3]]


@contextmanager
def scratch(engine):
    plan.base.ref.clean(engine)
    lib = engine.L
    b = lib.llama_batch_init(110, 0, 1)
    try:
        yield b
    finally:
        lib.llama_batch_free(b)


def layout(rows):
    n = len(rows) // 2
    if n not in (26, 55) or len(rows) != 2 * n:
        return None
    a, b = rows[:n], rows[n:]
    src, dst = a[0][2], b[0][2]
    need(
        0 <= src < 15
        and dst == src + 1
        and all(
            r[1:] == [j, slot, j + 1 == n]
            for group, slot in ((a, src), (b, dst))
            for j, r in enumerate(group)
        ),
        "not adjacent cold prompts",
    )
    k = next((j for j in range(n) if a[j][0] != b[j][0]), n)
    need(0 < k < n, "need nonempty shared and divergent parts")
    return k, src, dst


def parts(rows, mode):
    need(mode in ("A", "X", "B", "C"), "unknown treatment")
    if mode in ("A", "X"):
        return [rows]
    k, _, _ = layout(rows)
    n = len(rows) // 2
    return [
        rows[:k] + (rows[n : n + k] if mode == "B" else []),
        rows[k:n] + rows[n + k :],
    ]


def run(engine, original, scratch_batch, rows, mode, now=monotonic_ns):
    """No fallback or reentry. Only called for enrolled, cold, split CPU pairs."""
    need(
        mode in ("B", "C")
        and not engine.gpu_layers
        and engine.recurrent
        and not engine.settings["kv_unified"]
        and not engine.shared
        and not engine.speculate
        and engine.pool is None
        and engine._argmax_only is None
        and not engine.prefix_reuse
        and engine.seqs == 16
        and engine.seq_ctx == 1024,
        "foreign execution path",
    )
    k, src, dst = layout(rows)
    lib = engine.L

    def pos():
        return [
            lib.llama_memory_seq_pos_max(engine.memory, slot) for slot in (src, dst)
        ]

    before = pos()
    need(before == [-1, -1], "live sequence")
    prefix, suffix = parts(rows, mode)
    events = []

    def invoke(physical):
        outputs = write(scratch_batch, physical)
        digest = sha(encode(read(scratch_batch)))
        start = now()
        picks = original(scratch_batch, outputs, evict=False)
        end = now()
        events.append([digest, len(physical), start, end, picks])
        return picks

    need(invoke(prefix) == [], "unexpected prefix output")
    mid = pos()
    need(mid == [k - 1, (-1 if mode == "C" else k - 1)], "wrong prefix state")
    copy = None
    if mode == "C":
        # Separate streams require a full copy. The next decode applies the
        # queued buffer update, so the copy call alone is *not* the cost.
        start = now()
        lib.llama_memory_seq_cp(engine.memory, src, dst, 0, -1)
        copy = [src, dst, 0, -1, start, now()]
    ready = pos()
    need(ready == [k - 1] * 2, "unavailable prefix")
    picks = invoke(suffix)
    final = pos()
    need(final == [len(rows) // 2 - 1] * 2 and len(picks) == 2, "incomplete suffix")
    return picks, [events, copy, [before, mid, ready, final]]
