"""Generate and invert three matched edits on a previously verified CUDA source.

Only a closed address language and the selected paired kernels are accepted.
The two disjoint asynchronous-copy sets always precede the same commit.
"""

from ironmule import expert_address as search
from ironmule._experience_store import encode, sha

from . import dream_nibble521_cuda as lift
from . import dream_nibble531_screen as screen
from .dream_match import need

g = lift.g
ANCESTOR = "630869d5ed64be88e31968e16b767a78d5328625145e48592f036f3b7394866d"
SCOPE = "65bee36fb8876c6a94ce1e14406b011e2ca53715c6c7161c65ade0939e8ab8c6"
PICK = "df3408c66db3072a5a9a7c3de8bfec840743e8a2e2fac0bc736cf9b9734910dc"
Y = "            const int *src=y+ncols_y*(2*kb0+part)*36+(valid?im480_from(panel,col):0);"
COMMIT = '        asm volatile("cp.async.commit_group;" ::: "memory");'
START = "IM275_FN void im480_issue("
PART = "    if (tid < 144) {"
WEIGHT = "#pragma unroll\n        for (int step=0; step<2; ++step) {"
LOOP = "        const int kb0=index459+1;"
ROW = "                x,x_gate,offset_x+kb0,r,stride_row_x);"
RELATIVE = lift.READ.replace("[%4]", "[%4+144]")


def term(t):
    need(type(t) is search.Offset, "nonlinear offset")
    parts = []
    if t.column:
        parts.append(f"{t.column * 4}*col")
    if t.panel:
        parts.append(str(t.panel * 288))
    return "(" + "+".join(parts or ["0"]) + ")"


def compile_offset(expr):
    need(
        type(expr) is search.Address
        and expr.valid()
        and expr.anchor == search.Offset(1, 0),
        "unknown anchor",
    )
    return (
        "            const int *base533=y+ncols_y*(2*kb0+part)*36+"
        + term(expr.anchor)
        + ";\n"
        "            const int *src=base533+(panel ? (valid ? "
        + term(expr.present)
        + " : "
        + term(expr.missing)
        + ") : 0);"
    )


def exchange(text, relative, reverse, expr):
    start = text.index(START)
    left = text.index(PART, start)
    right = text.index(WEIGHT, left)
    end = text.index(COMMIT, right)
    first, second = text[left:right], text[right:end]
    need(
        first.count("cp.async.cg.shared.global")
        == second.count("cp.async.cg.shared.global")
        == 1
        and first.count(Y) == 1
        and "step<2" in second
        and "tid%8" in second
        and "tile_x" not in first
        and "tile_y" not in second
        and "panel" in first,
        "different regions",
    )
    chosen = g.CHANGE(first, Y, compile_offset(expr)) if relative else first
    return first + second, second + chosen if reverse else chosen + second


def adjacent(text):
    # The next Q4_K block has the same row and K index plus one. Its
    # pointer is consumed by a fixed relative-address load at the same
    # point in the second step. It never advances past a panel's bound.
    left = text.index(LOOP)
    right = text.index(lift.ISSUE[1], left)
    body = text[left:right]
    need(
        body.count(ROW) == body.count(lift.READ) == 1
        and "im480_tid(tid)" in body
        and text.count(LOOP) == 2
        and "sizeof(block_q4_K)==144" in text,
        "unknown adjacent block",
    )
    change = g.CHANGE(body, ROW, ROW.replace("offset_x+kb0", "offset_x+index459"))
    return body, g.CHANGE(change, lift.READ, RELATIVE)


def lower(header, a, pin, mask, expr):
    need(
        type(mask) is int
        and 0 <= mask < 8
        and a.program.paired
        and pin["name"] == lift.base.symbol(a)
        and sha(header) == pin["full"]
        and type(expr) is search.Address
        and expr.valid(),
        "unrecognized input",
    )
    parent = header.decode("utf8")
    need(
        parent.count(START) == 1
        and parent.count(Y) == 1
        and parent.count(lift.READ) == 4
        and RELATIVE not in parent,
        "unexpected header",
    )
    sequence = []
    if mask & 5:
        sequence.append(exchange(parent, bool(mask & 1), bool(mask & 4), expr))
    if mask & 2:
        sequence.append(adjacent(parent))
    after = parent
    for old, new in sequence:
        need(new not in after and old != new, "repeated edit")
        after = g.CHANGE(after, old, new)
    check = after
    for old, new in reversed(sequence):
        check = g.CHANGE(check, new, old)
    need(
        check == parent
        and (after == parent) == (mask == 0)
        and after.count(lift.READ) + after.count(RELATIVE) == 4
        and after.count("cp.async.") == parent.count("cp.async.")
        and after.count("asm volatile(") == parent.count("asm volatile("),
        "not invertible",
    )
    return after.encode()


def wrap(header, a):
    p = a.program
    normalized = g.CHANGE(header.decode(), lift.base.symbol(a), g.symbol(p), 2).encode()
    part = g.wrap(normalized, p)
    part = g.CHANGE(part, "inspect495_" + p.key, "inspect516_" + a.key)
    part = g.CHANGE(part, g.symbol(p), lift.base.symbol(a), 2)
    return part


def parents(pair, proof, previous, ancestor, menu):
    need(
        sha(pair) == g.PAIRED
        and sha(encode(proof) + b"\n") == PICK
        and sha(encode(previous) + b"\n") == lift.MANIFEST
        and sha(encode(ancestor) + b"\n") == ANCESTOR,
        "changed baseline",
    )
    plan = proof["plan"]["draft"]
    lift.base.oracle.prepare(plan)
    _, route = g.schedule()
    results = {}
    for k, a in menu.items():
        chosen = plan["per_nibble"]["high"]["selected"]
        v, stub = lift.base.lower(pair, route, a, chosen)
        parent = previous["entries"][k]
        current = ancestor["entries"][k]
        need(
            sha(stub.encode()) == parent["stub"] and parent["name"] == current["name"],
            "changed stub",
        )
        header, source = lift.lift(v, a, parent)
        need(
            source == wrap(header, a)
            and sha(source.encode()) == current["stub"]
            and sha(header) == current["full"],
            "wrong lift",
        )
        results[k] = (a, header, current)
    return results


def prepare(stock, raw, pair, proof, previous, ancestor, book, protocol):
    need(sha(protocol) == SCOPE, "unknown experiment")
    decision = search.plan(book)
    actions = screen.actions()
    originals = parents(
        pair, proof, previous, ancestor, {k: actions[k] for k in decision["controls"]}
    )
    recipe = g.base.compile_steps(raw, False)
    need(
        sha(encode(recipe)) == ancestor["recipe"]
        and sha(stock[g.base.INSTANTIATION]) == g.g.UNIT,
        "unexpected build",
    )
    expr, _ = search.synthesize()
    units = {}
    entries = {}
    batches = {}
    for key in decision["treatments"]:
        parts = []
        entries[key] = {}
        for name, (a, baseline, pin) in originals.items():
            header = lower(baseline, a, pin, int(key), expr)
            code = wrap(header, a)
            # Two compensation locations can share the same mask. Disambiguate
            # every helper, even in the unchanged repackaging control.
            original = "_z495" + a.program.key
            suffix = "_z533" + a.key
            need(original in code and suffix not in code, "helper collision")
            part = code.replace(original, suffix)
            need(part.replace(suffix, original) == code, "name collision")
            parts.append(part)
            entries[key][name] = {
                "full": sha(header),
                "stub": sha(part.encode()),
                "previous": pin["full"],
                "name": pin["name"],
            }
        code = g.CHANGE(
            stock[g.base.INSTANTIATION].decode(),
            "DECL_MMQ_CASE(GGML_TYPE_Q4_K);",
            "\n".join(parts),
        )
        need(
            code.count("<<<") == len(parts) == 8
            and all(code.count(x["name"]) == 2 for x in entries[key].values()),
            "unbound launch",
        )
        source = code.encode()
        inputs = stock | {g.base.INSTANTIATION: source}
        units[key] = {
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "source": sha(source),
            "arms": list(originals),
        }
        batches[key] = inputs, recipe
    need(
        len({member["full"] for unit in entries.values() for member in unit.values()})
        == 64,
        "duplicate edit",
    )
    return batches, {
        "entries": entries,
        "units": units,
        "previous": ANCESTOR,
        "plan": decision,
        "scope": SCOPE,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "toolchain": screen.TOOLCHAIN,
        "device": False,
        "service": False,
        "grant": False,
    }
