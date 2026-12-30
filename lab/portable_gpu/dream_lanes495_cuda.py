"""Synthesize coefficient transport from the two immutable J8 parent headers."""

from itertools import permutations

from ironmule import warp_coefficient as channels
from ironmule._experience_store import encode, sha

from . import dream_pairs480_build as base
from . import dream_pairs483_screen as g
from . import dream_pairs489_defer as delayed
from .dream_match import need

PLAN = "cd5b4afe0601c7fe5d985b8d694260c6c903d079292786ebde04edadf1b551dd"
PARENT = base.gen.PARENT
PAIRED = "e475bd1861129a5193b736347106f87d93249460621caf2757e6717854f70f30"
WRITER = "11e5db8db342a691a95350460403cd6180b8af13d508c12825b568ba3a782f45"
PARENT_CODE = "52144160dbaddba6ab71d54fd0cd1c0f8d87fe8f5f40ab35ef5bb7450e273b14"
PAIRED_CODE = "4bb3bb74aa75085f6999c4e71127956b0015f6287b4407354c11d9d53c043173"
CHANGE = base.gen._change
INIT = "        half2 kept433[4];"
ASSIGN = "                kept433[l]=dm*make_half2(sc, mn);"
CONTROLS = ("sw0", "pw0")
STEMS = base.gen.SYMBOL, delayed.code.name("read03")


def symbol(program):
    need(type(program) is channels.Program, "unknown source program")
    return (
        STEMS[int(program.paired)]
        if program.key in CONTROLS
        else "im_lanes495_" + program.key
    )


def schedule():
    # The producer's row invariant is checked against the exact declaration.
    rows = [((t & 28) >> 2) | ((t & 2) << 2) for t in range(0, 32, 2)]
    plan = channels.exchange.from_rows(rows)
    solved = []
    for bits in permutations(range(1, 5)):
        schedule = channels.exchange.Schedule((0, *bits))
        route = channels.resolve(schedule)
        if route:
            solved.append((schedule, route))
    need(len(solved) == 1 and solved[0][0] == plan, "row assignment is ambiguous")
    lane = solved[0][1]
    need(lane.width == 4 and lane.words == (0, 1, 2, 3), "cannot encode derived source")
    return plan, lane


def channel(route, program, row):
    """Lower one row as a packed transfer or two independently widened words."""
    need(
        type(route) is channels.Segment
        and type(row) is int
        and row in (0, 1)
        and type(program) is channels.Program,
        "unknown operand",
    )
    if program.segmented:
        x, y = route.words[row * 2 : row * 2 + 2]
        need(y == x + 1 and route.width == 4, "incompatible supplier")
        index = f"({x}+(g>>2))"
        width = route.width
    else:
        index = f"im433_owner(threadIdx.x,{row},g)"
        width = 32

    def send(value):
        return f"__shfl_sync(0xffffffffu, {value}, {index}, {width})"

    packed = "__half22float2(" + send("kept433[g & 3]") + ")"
    wide = (
        "make_float2("
        + send("scale495[g & 3].x")
        + ","
        + send("scale495[g & 3].y")
        + ")"
    )
    rhs = wide if program.mask == 15 else packed
    if 0 < program.mask < 15:
        rhs = f"(({program.mask}u >> (g & 3)) & 1u) ? {wide} : {packed}"
    return f"                gathered433[{row}]={rhs};"


def lower(parent, program, route):
    """Keep the original global dispatch and full guard until the screen is built."""
    need(
        type(program) is channels.Program
        and type(parent) is bytes
        and sha(parent) == (PAIRED if program.paired else PARENT),
        "wrong coefficient parent",
    )
    need(route == channels.Segment(4, (0, 1, 2, 3)), "supplier differs")
    text = parent.decode("utf8")
    n = 4 if program.paired else 2
    exact = "IM275_FN int im418_writer(int tid) { return ((tid & 28) >> 2) | ((tid & 224) >> 1) | ((tid & 2) << 2); }"
    need(
        text.count(exact) == 1 and text.count(INIT) == text.count(ASSIGN) == n,
        "unbound source",
    )
    if program.key in CONTROLS:
        return parent
    text = CHANGE(text, STEMS[int(program.paired)], symbol(program), 2)
    if program.mask:
        text = CHANGE(text, INIT, INIT + "\n        float2 scale495[4];", n)
        # Keep the original half multiplication as the only rounding point.
        wide = "scale495[l]=__half22float2(kept433[l]);"
        if program.mask != 15:
            wide = f"if (({program.mask}u >> l) & 1u) " + wide
        text = CHANGE(text, ASSIGN, ASSIGN + "\n                " + wide, n)
    for row in (0, 1):
        previous = channel(route, channels.Program(program.paired, False, 0), row)
        revised = channel(route, program, row)
        text = CHANGE(text, previous, revised, n)
    if program.segmented:
        owner = "IM275_FN int im433_owner(int lane, int row_half, int g) { return (lane & 28) | (2*row_half) | (g>>2); }\n"
        text = CHANGE(text, owner, "")
        need("im433_owner(" not in text, "unresolved full warp")
    need(
        text.count(ASSIGN) == n and text.count("18720, stream>>>") == 1,
        "launch or product changed",
    )
    return text.encode("utf8")


def extract(header, program):
    need(
        type(header) is bytes and type(program) is channels.Program,
        "foreign device source",
    )
    start = (
        "#ifdef " + (base.gen.MARKER if program.paired else base.gen.ORIGINAL) + "\n"
    )
    end = "\n#endif\nstruct mmq_args {"
    text = header.decode("utf8")
    need(text.count(start) == 2 and text.count(end) == 1, "foreign section")
    part = text[text.index(start) + len(start) : text.index(end)]
    need(
        part.count(symbol(program)) == 1
        and part.count("__global__") == 1
        and part.count("__launch_bounds__(256, 1)") == 1
        and part.count("#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ == 860") == 2,
        "unbound kernel",
    )
    return part


def wrap(header, program):
    # Reuse the same restricted screen stub as the prior control study.
    reference = "tg" if program.paired else g.BASE
    name = symbol(program)
    normalized = extract(header, program)
    if name != g.symbol(reference):
        normalized = CHANGE(normalized, name, g.symbol(reference))
    body = g.wrap(normalized, reference)
    if name != g.symbol(reference):
        body = CHANGE(body, g.symbol(reference), name, 2)
    body = CHANGE(body, "inspect483_" + reference, "inspect495_" + program.key)
    old = "_s" + reference
    new = "_z495" + program.key
    need(
        new not in body and old not in normalized and name.count(old) == 0,
        "symbol collision",
    )
    return body.replace(old, new)


def prepare(stock, raw, plan):
    need(
        sha(plan) == PLAN and sha(stock[base.INSTANTIATION]) == g.UNIT,
        "different protocol",
    )
    single = base.parent(stock, raw)
    pair, writer = delayed.complete(single, stock[base.WRITER], "h130101")
    need(sha(pair) == PAIRED and sha(writer) == WRITER, "different branch")
    parents = (single, pair)
    schedule_, route = schedule()
    coverage = [channels.verify(schedule_, route, grouped=p) for p in (False, True)]
    keys = channels.corpus()
    recipe = base.compile_steps(raw, False)
    units = {}
    entries = {}
    files = {}
    for i, programs in enumerate(channels.panel()):
        tag = f"b{i}"
        bodies = []
        for program in programs:
            parent = parents[int(program.paired)]
            body = lower(parent, program, route)
            stub = wrap(body, program)
            bodies.append(stub)
            entries[program.key] = {
                "name": symbol(program),
                "unit": tag,
                "full": sha(body),
                "stub": sha(stub.encode()),
                "parent": sha(parent),
                "program": [program.paired, program.segmented, program.mask],
                "prediction": program.forecast(),
                "control": CONTROLS[int(program.paired)],
            }
        code = CHANGE(
            stock[base.INSTANTIATION].decode("utf8"),
            "DECL_MMQ_CASE(GGML_TYPE_Q4_K);",
            "\n".join(bodies),
        )
        need(
            code.count("<<<") == len(programs)
            and all(code.count(symbol(t)) == 2 for t in programs),
            "unbound targets",
        )
        content = code.encode()
        inputs = stock | {base.INSTANTIATION: content}
        units[tag] = {
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "source": sha(content),
            "arms": [p.key for p in programs],
        }
        files[tag] = inputs, recipe
    need(
        set(entries) == set(keys) and len({e["full"] for e in entries.values()}) == 64,
        "incomplete corpus",
    )
    return files, {
        "units": units,
        "entries": entries,
        "writer": sha(writer),
        "protocol": PLAN,
        "coverage": coverage,
        "legal": 1,
        "tested": 24,
        "suppliers": list(route.words),
        "segment": route.width,
        "clamp": route.clamp,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "device": False,
    }
