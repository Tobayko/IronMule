"""Lower a proven integer block index independently at each pointer site."""

from ironmule import expert_tile_index as decision
from ironmule._experience_store import encode, sha

from . import dream_address537_cuda as challenge
from .dream_match import need

parent = challenge.parent
prune = challenge.prune
g = parent.g
MATCHED = "1cc845ac990ab1036c828a5895bfa5043a0cf7acffd33d239a06ff0a409481eb"
BUNDLE = challenge.BUNDLE
BASE = "ggml_cuda_mmq_x_row<block_q4_K,true>(\n"
NORMAL = BASE + parent.ROW
ADJACENT = NORMAL.replace("offset_x+kb0", "offset_x+index459")
ENTRY = "static_assert(J == 8 && row_stride == 8,"
GATE = "const int x480=(expert487*512+row480)*row_stride;"
ROW = "return block*64+(code>8?32:0);"


def proposal(original, scores):
    plan = decision.select_experiment(original, scores, [challenge.MATCHED, MATCHED])
    need(
        plan["next"] == "fold_integer_block_index"
        and len(plan["hypotheses"]) == 6
        and plan["parent"] == "2",
        "unexpected response",
    )
    return plan


def expression(program, operator, k):
    layout = decision.Layout()
    decision.proof(layout, program)
    need(
        operator in ("+", "|")
        and k in ("kb0", "index459")
        and program == decision.discover(layout)
        and all(0 <= s < 8 for m, s in program.runs),
        "unsupported reader",
    )
    terms = ["offset_x", k, *[f"((r&{m})<<{s})" for m, s in program.runs]]
    block = operator.join(terms)
    return f"reinterpret_cast<const block_q4_K *>((r&{program.select})?x_gate:x)+({block});"


def lower(source, previous, item):
    need(
        sha(source) == previous["full"]
        and set(item) == {"operator", "sites"}
        and type(item["sites"]) is int
        and item["sites"] in (1, 2, 3),
        "invalid block intervention",
    )
    chosen = item["sites"]
    op = item["operator"]
    text = source.decode()
    need(
        all(
            text.count(x) == 1
            for x in (
                ENTRY,
                GATE,
                ROW,
                parent.START,
                parent.RELATIVE,
                "void im480_process(",
            )
        )
        and text.count(parent.LOOP) == 2
        and "sizeof(block_q4_K)==144" in text
        and "const int r=im275_writer_row(tid, step);" in text,
        "unexpected reader",
    )
    start = text.index(parent.START)
    middle = text.index(parent.COMMIT, start)
    end = text.index("void im275_process(", middle)
    head, payload, headers, tail = (
        text[:start],
        text[start:middle],
        text[middle:end],
        text[end:],
    )
    need(
        payload.count(NORMAL) == 1
        and headers.count(NORMAL) == headers.count(ADJACENT) == 1
        and "im480_tid(tid)" in headers
        and headers.count("im418_writer(") == 2
        and "tid%8" in payload
        and headers.index(NORMAL) < headers.index(ADJACENT),
        "address regions",
    )
    index = decision.discover(decision.Layout())
    current = expression(index, op, "kb0")
    previous_block = expression(index, op, "index459")
    first = g.CHANGE(payload, NORMAL, current) if chosen & 1 else payload
    second = (
        g.CHANGE(g.CHANGE(headers, NORMAL, current), ADJACENT, previous_block)
        if chosen & 2
        else headers
    )
    restored_first = g.CHANGE(first, current, NORMAL) if chosen & 1 else first
    restored_second = (
        g.CHANGE(g.CHANGE(second, current, NORMAL), previous_block, ADJACENT)
        if chosen & 2
        else second
    )
    result = head + first + second + tail
    need(
        text == head + restored_first + restored_second + tail
        and result != text
        and result.count("asm volatile(") == text.count("asm volatile(")
        and result.count("cp.async.") == text.count("cp.async.")
        and result.count(BASE) == text.count(BASE) - (chosen & 1) - (chosen & 2),
        "unproven edit",
    )
    return result.encode()


def prepare(stock, raw, ancestors, baseline, original, scores):
    need(sha(encode(baseline) + b"\n") == BUNDLE, "unverified addresses")
    plan = proposal(original, scores)
    expr, _ = parent.search.synthesize()
    recipe = g.base.compile_steps(raw, False)
    need(
        sha(encode(recipe)) == baseline["recipe"]
        and sha(stock[g.base.INSTANTIATION]) == g.g.UNIT,
        "unrecognized compiler settings",
    )
    groups = {}
    entries = {}
    units = {}
    key = g.base.INSTANTIATION
    for j, item in enumerate(plan["hypotheses"]):
        group = str(j)
        program = item
        arms = plan["arms"]
        parts = []
        entries[group] = {}
        for name in arms:
            a, header, pin = ancestors[name]
            previous = baseline["entries"][plan["parent"]][name]
            control = prune.lower(header, a, pin, int(plan["parent"]), expr)
            revised = lower(control, previous, program)
            stub = parent.wrap(revised, a).replace(
                "_z495" + a.program.key, "_z533" + a.key
            )
            parts.append(stub)
            entries[group][name] = {
                "full": sha(revised),
                "stub": sha(stub.encode()),
                "previous": previous["full"],
                "name": previous["name"],
            }
        code = g.CHANGE(
            stock[key].decode(), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", "\n".join(parts)
        )
        need(
            code.count("<<<") == len(arms) == 8
            and all(code.count(x["name"]) == 2 for x in entries[group].values()),
            "unexpected dispatch",
        )
        src = code.encode()
        inputs = stock | {key: src}
        units[group] = {
            "source": sha(src),
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "arms": arms,
        }
        groups[group] = inputs, recipe
    need(
        len({row["full"] for v in entries.values() for row in v.values()}) == 48,
        "duplicate source",
    )
    return groups, {
        "entries": entries,
        "units": units,
        "previous": BUNDLE,
        "plan": plan,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "toolchain": parent.screen.TOOLCHAIN,
        "device": False,
        "service": False,
        "grant": False,
    }
