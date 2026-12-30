"""Synthesize a static block index for exactly one released packet source."""

from ironmule._experience_store import encode, sha

from . import dream_packets560_cut as cut
from .dream_match import need

mix = cut.old.code
tiles = mix.tiles
code = mix.code
g = mix.g
PINS = (
    "d7a0070b5c5166e8e8737c994265d173b0462c70e33a016889b9e4ae5ab30953",
    "14f4604208367611683d7f0c9140b1b74194ce9868b2ca08e5dfbc614c109764",
    "58aed6a158d642ab2230c7421f06337196bf9529c1546f04cca85e0875567ea1",
    "785904e7addc96dbd56330ee1a9c44e37865a75023d32fc16a8457cbc8ebc6f7",
    "d55cfd4c433f5a9e4f64302b7e647b7c1a9381194b8724197ddabe5f98765dc7",
)


def proposal(design, census, scores, trace, protocol):
    need(
        tuple(sha(encode(y) + b"\n") for y in (design, census, scores))
        + (sha(encode(trace)), sha(protocol))
        == PINS
        and not any(
            scores[k]
            for k in ("device", "service", "g2", "grant", "winner", "eligible")
        ),
        "unverified source",
    )
    good = [k for k in scores["order"] if not scores["by_cell"][k]["additional"]]
    need(set(good) == set(trace) and len(good) == 4, "not a matched terminal")
    options = []
    for op in ("+", "|"):
        for tag in good:
            i = tag[0]
            row = trace[tag]["row"]
            obs = scores["by_cell"][tag]
            need(
                design["plan"]["variants"][int(i)] == [False, 1 << row]
                and obs["label"]["veto"] == ["opcode"]
                and obs["extra"] == {"IADD3.X": 1}
                and obs["image"] == census[tag]["body"]["code"],
                "carry not isolated",
            )
            options.append({"row": row, "operator": op, "source": i})
    layout = tiles.Layout(tile=64)
    proof = tiles.proof(layout, tiles.discover(layout))
    need(
        {i["row"] for i in options} == set(range(4))
        and proof["max_byte"] < 1 << 31
        and proof["identities"] == 2 * layout.end,
        "unknown layout",
    )
    return {
        "next": "merge_static_row",
        "arms": design["plan"]["arms"],
        "proof": proof,
        "variants": options,
        "focus": good,
        "inputs": list(PINS),
        "trace": trace,
        "device": False,
        "grant": False,
        "service": False,
        "g2": False,
        "ttft": None,
    }


def expression(operator):
    need(
        type(operator) is str and operator in ("+", "|"), "unsupported bit combination"
    )
    layout = tiles.Layout(tile=64)
    index = tiles.discover(layout)
    tiles.proof(layout, index)
    need(all(s >= 0 for _, s in index.runs), "negative shift")
    row = operator.join(["offset_x", *[f"((r&{m})<<{s})" for m, s in index.runs]])
    return f"reinterpret_cast<const block_q4_K *>((r&{index.select})?x_gate:x)+(({row})+kb0);"


def lower(source, pin, variant):
    need(
        sha(source) == pin["full"]
        and set(variant) == {"row", "operator", "source"}
        and type(variant["row"]) is int
        and 0 <= variant["row"] < 4
        and str(variant["row"]) == variant["source"],
        "stale release",
    )
    row = variant["row"]
    text = source.decode()
    original = mix.release_link(1 << row)
    previous = code.folder.NORMAL.replace(
        "kb0,r,", f"kb0,im275_writer_row(tid, {row}),"
    )
    need(
        text.count(code.SPATIAL) == 1
        and text.index("IM275_FN void im440_issue(")
        < text.index(original)
        < text.index(code.synth.START)
        and "row_stride == 8" in text
        and "const int row = blockIdx.y * 64;" in text
        and "const int offset_x = (expert487 * 512 + row) * row_stride;" in text
        and original.count(f"const int r=im275_writer_row(tid, {row});") == 1
        and original.count(previous) == 1,
        "unrecognized static geometry",
    )
    new = expression(variant["operator"])
    change = g.CHANGE(original, previous, new)
    result = g.CHANGE(text, original, change)
    need(
        g.CHANGE(result, change, g.CHANGE(change, new, previous)) == text
        and result.count("asm volatile(") == text.count("asm volatile(")
        and result.count("odd554") == text.count("odd554")
        and result.count(code.READ) == text.count(code.READ),
        "more than one edit",
    )
    return result.encode()


def released(parents, design, group, name):
    a, control, shared, pins = parents[name]
    original = mix.lower(control, shared, pins, design["plan"]["variants"][int(group)])
    pin = design["entries"][group][name]
    need(sha(original) == pin["full"], "wrong treatment")
    return a, original, pin


def prepare(stock, raw, parents, design, census, scores, trace, protocol):
    plan = proposal(design, census, scores, trace, protocol)
    recipe = g.base.compile_steps(raw, False)
    key = g.base.INSTANTIATION
    need(
        sha(encode(recipe)) == design["recipe"] and sha(stock[key]) == g.g.UNIT,
        "unexpected production configuration",
    )
    batches, entries, units = {}, {}, {}
    for i, choice in enumerate(plan["variants"]):
        arm = str(i)
        entries[arm] = {}
        parts = []
        for name in plan["arms"]:
            action, original, parent = released(parents, design, choice["source"], name)
            content = lower(original, parent, choice)
            stub = code.wrap(content, action)
            parts.append(stub)
            entries[arm][name] = {
                "name": parent["name"],
                "full": sha(content),
                "previous": parent["full"],
                "stub": sha(stub.encode()),
            }
        code_text = g.CHANGE(
            stock[key].decode(), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", "\n".join(parts)
        )
        need(
            code_text.count("<<<") == 8
            and all(code_text.count(x["name"]) == 2 for x in entries[arm].values()),
            "replaced dispatch",
        )
        src = code_text.encode()
        inputs = stock | {key: src}
        units[arm] = {
            "source": sha(src),
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "arms": plan["arms"],
        }
        batches[arm] = inputs, recipe
    already = {
        x["full"] for group in design["entries"].values() for x in group.values()
    }
    need(
        len({r["full"] for v in entries.values() for r in v.values()} - already) == 64,
        "duplicate intervention",
    )
    return batches, {
        "entries": entries,
        "units": units,
        "previous": PINS[0],
        "plan": plan,
        "recipe": design["recipe"],
        "shared_bytes": 18720,
        "toolchain": design["toolchain"],
        "device": False,
        "service": False,
        "grant": False,
    }
