"""One CPU-only partition intervention. No schedule is used for serving."""

import base64
import os
import resource
import sys
import time
from unittest.mock import patch

from ironmule import partition_probe as probe
from ironmule._experience_store import encode, sha

from . import dream_offset_worker as origin
from .dream_match import need

base = origin.base
clock = time.monotonic_ns
# Case, changed client or independent equal pair, crossed decode boundary.
# The separate evaluator derives the original pair from byte-pinned evidence.
FIXTURES = ((7, 9, 10), (9, 9, 10), (11, 2, None), (14, 0, None))


def agenda():
    for case, client, cut in FIXTURES:
        sizes, initial, _, _ = origin.CASES[case]
        for spec in probe.interventions(sizes, initial, client, boundary=cut):
            yield case, spec


def rows_for(ids, order, answers, slots, prefill):
    for slot in slots:
        j = order[slot]
        if prefill:
            need(not answers[j], "duplicate prefill")
            for pos, token in enumerate(ids[j]):
                yield token, pos, slot, pos + 1 == len(ids[j])
        else:
            need(len(answers[j]) == 1, "missing prefill")
            yield answers[j][0], len(ids[j]), slot, True


def issue(e, rows):
    """Observe the actual batch at the native call and require a single execution."""
    decode = e.L.llama_decode
    receipts = []

    def invoke(ctx, batch):
        need(
            ctx == e.ctx and batch.n_tokens == len(rows) and not receipts,
            "unexpected retry",
        )
        for i, (token, pos, slot, last) in enumerate(rows):
            need(
                batch.n_seq_id[i] == 1
                and batch.seq_id[i][0] == slot
                and batch.token[i] == token
                and batch.pos[i] == pos
                and bool(batch.logits[i]) == last,
                "altered batch",
            )
        begin = clock()
        rc = decode(ctx, batch)
        end = clock()
        need(rc == 0, "native error")
        receipts.append([begin, end])
        return rc

    with patch.object(e.L, "llama_decode", invoke):
        picks = e._decode(rows, evict=False)
    need(len(receipts) == 1, "missing execution")
    return receipts[0], picks


def play(e, ids, spec):
    e._clear()
    order = spec["order"]
    answers = [[] for _ in ids]
    calls = []
    vectors = []
    for phase in ("prefill", "decode"):
        prefill = phase == "prefill"
        for slots in spec[phase]:
            rows = list(rows_for(ids, order, answers, slots, prefill))
            indices = [i for i, row in enumerate(rows) if row[-1]]
            need(
                1 <= len(rows) <= 320 and len(indices) == len(slots),
                "unexpected outputs",
            )
            window, picks = issue(e, rows)
            hashes = origin.trace.previous.w.head.trial.logits(e, indices, picks)
            inputs = []
            for slot, index, choice, digest in zip(
                slots, indices, picks, hashes, strict=True
            ):
                j = order[slot]
                need(0 <= choice < e.n_vocab, "out of range")
                inputs.append(sha(encode(ids[j] if prefill else answers[j])))
                answers[j].append(choice)
                if j == spec["target"]:
                    ptr = e.L.llama_get_logits_ith(e.ctx, index)
                    vals = e.np.ctypeslib.as_array(ptr, shape=(e.n_vocab,))
                    data = vals.tobytes()
                    need(vals.dtype.str == "<f4" and sha(data) == digest, "readback")
                    vectors.append(base64.b64encode(data).decode("ascii"))
            calls.append(
                {
                    "phase": phase,
                    "slots": slots,
                    "rows": len(rows),
                    "outputs": indices,
                    "inputs": inputs,
                    "native": window,
                    "picks": picks,
                    "distributions": hashes,
                }
            )
    need(all(len(x) == 2 for x in answers) and len(vectors) == 2, "incomplete response")
    return {"calls": calls, "answers": answers, "vectors": vectors}


def run(binary, stage, index):
    conditions = list(agenda())
    need(
        stage == "stock"
        and binary == origin.STOCK
        and 0 <= index < len(conditions) == 40,
        "unregistered partition",
    )
    case, spec = conditions[index]
    model, identity = base.setup(binary)
    with (
        base.closing(base.trace.GgufTokenizer(str(model))) as tok,
        base.engine(model) as e,
    ):
        need(
            e.n_vocab == 248320
            and not any(
                (
                    e._moe_ordered,
                    e._moe_join,
                    e._moe_short,
                    e._moe_lead,
                    e._moe_bins,
                    e._moe_handoff,
                    e.prefix_reuse,
                    e.pack,
                    e.gpu_layers,
                )
            )
            and e.settings["flash_attn"]
            and e.recurrent
            and e._argmax_only is None
            and e.pilot is None,
            "uncontrolled engine",
        )
        e.prefill_batch = True
        ids, times, texts = origin.prompts(tok, case)
        started = clock()
        result = play(e, ids, spec)
        finished = clock()
    with patch.object(base.trace, "LIBS", identity["native"]):
        base.trace.loaded(base.trace.gg.bindings())
    need(os.sched_getaffinity(0) == {0, 1}, "changed affinity")
    return dict(
        stage=stage,
        index=index,
        case=case,
        spec=spec,
        identity=identity,
        tokenization=times,
        text_digest=texts,
        inputs=base.prior.panel.receipt(ids),
        span=[started, finished],
        rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
        **result,
    )


if __name__ == "__main__":
    sys.stdout.buffer.write(
        encode(run(sys.argv[1], sys.argv[2], int(sys.argv[3]))) + b"\n"
    )
