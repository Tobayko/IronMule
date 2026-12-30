"""Factor the two headers and ablate one K reuse edge independently."""

from functools import lru_cache

from ironmule import expert_packet_links as links
from ironmule import expert_tile_index as tiles
from ironmule._experience_store import encode, sha

from . import dream_packets554_cuda as code
from .dream_match import need

synth = code.synth
g = synth.g
PINS = (
    "1fbe7492c2000cf5c7f3fe023e4d5d77850fd4743e762d16a09f0ea84e7d5b9e",
    "7879e3f7f4d1c4ef7a4bd0c84e628032f5a146a3b9f8092032b6cbcd6d7eb18c",
    "c052f15da17967a775bc0bcb3c247c991f81e2993a1d601649652148b36da49e",
    "b390627d719dcb7131bfd5052d5de6dbc56415fdeb42fc1dbf9a40698777f1cd",
)


def proposal(design, report, census, protocol):
    need(
        tuple(sha(encode(y) + b"\n") for y in (design, report, census))
        + (sha(protocol),)
        == PINS
        and not any(
            report[k]
            for k in ("device", "service", "g2", "grant", "winner", "eligible")
        ),
        "unrecognized packet results",
    )
    plan = links.propose(
        report["by_cell"],
        census,
        design["plan"]["arms"],
        design["plan"]["threshold"][0],
    )
    layout = tiles.Layout(tile=64)
    check = tiles.proof(layout, tiles.discover(layout))
    need(
        plan["next"] == "release_one_link"
        and len(plan["variants"]) == 10
        and plan["prior"] == [[False, 15], [False, 0]]
        and check["identities"] == 2 * layout.end,
        "unexpected geometry",
    )
    return plan | {"header": check, "source": list(PINS)}


@lru_cache(maxsize=4, typed=True)
def release_link(missing):
    need(type(missing) is int and missing in (1, 2, 4, 8), "not a one-link ablation")
    proof = links.cut(tiles.Layout(tile=64), missing)
    depth = code.compose(False, "2")
    blocks = depth.split("        {\n")
    need(len(blocks) == 5 and not blocks[0], "unknown packet grouping")
    changed = []
    for i, block in enumerate(blocks[1:]):
        rec = proof["packets"][i + 4]
        need(
            rec[1] == i
            and block.count(f"im275_writer_row(tid, {i})") == 2
            and block.count("odd554") == 2,
            "stale producer",
        )
        if rec[0] == 1:
            need(rec[2] == 0, "unbound source")
            block = g.CHANGE(block, "offset_x+(kb0-odd554)", "offset_x+kb0")
            block = g.CHANGE(block, "[%1+%2]", "[%1]")
            block = g.CHANGE(block, ', "n"(0+odd554*144) : "memory"', ' : "memory"')
            need(code.READ in block and "odd554" not in block, "unbound packet")
        else:
            need(rec == [0, i, 144], "unrecognized shared packet")
        changed.append("        {\n" + block)
    result = "".join(changed)
    need(
        result.count("odd554") == 6
        and result.count(code.READ) == 1
        and result.count("cp.async.") == 4,
        "incomplete ablation",
    )
    return result


@lru_cache(maxsize=1)
def address():
    layout = tiles.Layout(tile=64)
    index = tiles.discover(layout)
    proof = tiles.proof(layout, index)
    need(
        proof["max_byte"] < 1 << 31 and all(s >= 0 for _, s in index.runs),
        "unbound plane",
    )
    parts = ["offset_x", "index459", *[f"((r&{m})<<{s})" for m, s in index.runs]]
    return (
        f"reinterpret_cast<const block_q4_K *>((r&{index.select})?x_gate:x)+("
        + "|".join(parts)
        + ");"
    )


def lower(control, shared, pins, variant):
    need(
        tuple(sha(x) for x in (control, shared)) == pins
        and type(variant) is list
        and len(variant) == 2
        and type(variant[0]) is bool
        and type(variant[1]) is int,
        "unknown sources",
    )
    header, missing = variant
    start = control if missing == 15 else shared
    text = start.decode()
    original = text
    changes = []
    if missing not in (0, 15):
        changes.append((code.compose(False, "2"), release_link(missing)))
    if header:
        hook = "void im275_process("
        need(
            text.count(hook) == 1
            and "const int offset_x = (expert487 * 512 + row) * row_stride;" in text
            and "const int row = blockIdx.y * 64;" in text
            and "row_stride == 8" in text,
            "wrong layout",
        )
        tail = text[text.index(hook) :]
        original_load = code.folder.NORMAL
        need(
            tail.count(original_load) == 2
            and tail.count(synth.lift.READ) == 2
            and tail.count("const int r=im418_writer(tid), half_index=tid%2;") == 2,
            "unknown single headers",
        )
        offset = tail.index(synth.LOOP)
        even = tail[:offset]
        odd = tail[offset:]
        even = g.CHANGE(even, original_load, address())
        odd = g.CHANGE(
            g.CHANGE(odd, original_load, address()), synth.lift.READ, synth.RELATIVE
        )
        changes.append((tail, even + odd))
    for old, new in changes:
        text = g.CHANGE(text, old, new)
    check = text
    for old, new in reversed(changes):
        check = g.CHANGE(check, new, old)
    need(
        check == original
        and text.count("asm volatile(") == original.count("asm volatile(")
        and text.count("cp.async.") == original.count("cp.async.")
        and text.count(synth.RELATIVE) == 1 + int(header),
        "irreversible ablation",
    )
    return text.encode()


def parents(originals, design):
    result = {}
    for name, (control, action) in originals.items():
        pin = design["entries"]["0"][name]
        shared = code.lower(control, pin, design["plan"]["layouts"][2])
        pins = pin["full"], design["entries"]["2"][name]["full"]
        need((sha(control), sha(shared)) == pins, "wrong controls")
        result[name] = (action, control, shared, pins)
    return result


def prepare(stock, raw, originals, design, report, census, protocol):
    plan = proposal(design, report, census, protocol)
    previous = parents(originals, design)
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
        for name, (action, control, shared, pins) in previous.items():
            content = lower(control, shared, pins, choice)
            stub = code.wrap(content, action)
            parent = design["entries"]["0" if choice[1] == 15 else "2"][name]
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
        len({r["full"] for v in entries.values() for r in v.values()} - already) == 80,
        "duplicate intervention",
    )
    return batches, {
        "entries": entries,
        "units": units,
        "previous": PINS[0],
        "plan": plan,
        "recipe": design["recipe"],
        "shared_bytes": 18720,
        "toolchain": synth.screen.TOOLCHAIN,
        "device": False,
        "service": False,
        "grant": False,
    }
