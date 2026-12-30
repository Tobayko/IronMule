"""Emit warp-local coefficient transfers for isolated SM86 builds only."""

from ironmule import warp_exchange as exchange
from ironmule._experience_store import encode, sha

from . import dream_warp432 as planner
from .dream_match import need

old = planner.old
once = old.once
MARKER = "IRONMULE_WARP433_OFFLINE"
PIVOT = '        asm volatile("cp.async.commit_group;" ::: "memory");'
STORE = "((float2 *)tile_x)[im275_dm(r,4*half_index+l)]=__half22float2(dm*make_half2(sc, mn));"
ROW = "                    const int r = threadIdx.y*16 + tile<16,8,int>::get_i(l);\n"
READ = "const float2 dm=((const float2 *)tile_x)[im275_dm(r,g)];"
OPERATION = "                mma(C,A,B);"
FIELD = "IM275_FN int im275_dm(int r, int g) { return 16 + 26 * r + g; }"


def name(arm):
    need(type(arm) is str and arm in planner.ARMS, "unknown exchange")
    return "im_warp433_" + arm


def symbol(arm):
    identifier = name(arm)
    return old.gen.base.cuda.compact.fixed.SYMBOL.replace(
        "12im_fixed_mmq", str(len(identifier)) + identifier
    )


def _index(terms, argument):
    lowered = []
    for mask, shift in terms:
        expr = f"({argument} & {mask})"
        if shift:
            expr = f"({expr} {'>>' if shift < 0 else '<<'} {abs(shift)})"
        lowered.append(expr)
    return " | ".join(lowered)


def writer(schedule):
    need(type(schedule) is exchange.Schedule, "untyped producer")
    return (
        "IM275_FN int im418_writer(int tid) { return "
        + _index(schedule.producer, "tid")
        + "; }"
    )


def owner(schedule):
    need(type(schedule) is exchange.Schedule, "untyped supplier")
    return (
        "IM275_FN int im433_owner(int lane, int row_half, int g) { return "
        + _index(schedule.consumer, "lane")
        + f" | ({schedule.tag}*row_half) | (g>>2); }}"
    )


def _consumer(mode):
    # Both row results are broadcast before consuming either. Never mask
    # a lane for an inactive column. Its numeric contribution remains zero.
    text = OPERATION + "\n                float2 gathered433[2];"
    for j in (0, 1):
        leader = f"im433_owner(threadIdx.x,{j},g)"

        def send(field, leader=leader):
            return f"__shfl_sync(0xffffffffu, kept433[g & 3]{field}, {leader}, 32)"

        if mode == "warp_float2":
            value = f"make_float2({send('.x')},{send('.y')})"
        else:
            need(mode == "warp_half2", "unknown transfer")
            value = f"__half22float2({send('')})"
        text += f"\n                gathered433[{j}]={value};"
    return text


def _edits(cfg, design):
    source = exchange.Schedule(tuple(cfg["owner"]))
    previous = exchange.Schedule(tuple(design["schedule"]["previous"]["bits"]))
    if cfg["updated"]:
        yield writer(previous), writer(source)
    mode = cfg["mode"]
    if mode == "shared_float2":
        need(cfg["updated"], "duplicate shared control")
        return
    packed = mode == "warp_half2"
    dtype = "half2" if packed else "float2"
    product = "dm*make_half2(sc, mn)"
    value = product if packed else "__half22float2(" + product + ")"
    yield FIELD, owner(source)
    yield PIVOT, PIVOT + f"\n        {dtype} kept433[4];"
    yield STORE, "kept433[l]=" + value + ";"
    yield OPERATION, _consumer(mode)
    yield ROW, "                    // The warp supplied both coefficient rows.\n"
    yield READ, "const float2 dm=gathered433[l/2];"


def generate(stock, raw, design, arm):
    need(encode(design) == encode(planner.plan(raw)), "transport plan drift")
    target = name(arm)
    cfg = design["cases"][arm]
    base = cfg["base"]
    initial = old.generate(stock, raw, old.planner.plan(raw), base)
    need(sha(initial) == design["parents"][base]["source"], "parent digest")
    source = initial.decode("ascii")
    original = old.name(base)
    need(
        source.count(original) == source.count(old.MARKER) == 2
        and target not in source
        and MARKER not in source
        and source.count(
            "__launch_bounds__(256, 1)\nstatic __global__ void " + original + "("
        )
        == 1
        and source.count(
            original + "<8><<<block_nums_xy_tiling, block_dims, 28960, stream>>>("
        )
        == 1,
        "unknown entry or allocation",
    )
    rewritten = source
    operations = list(_edits(cfg, design))
    for before, after in operations:
        rewritten = once(rewritten, before, after)
    result = rewritten.replace(original, target).replace(old.MARKER, MARKER)
    restored = result.replace(target, original).replace(MARKER, old.MARKER)
    for before, after in reversed(operations):
        restored = once(restored, after, before)
    need(operations and source == restored, "irreversible intervention")
    return result.encode("ascii")
