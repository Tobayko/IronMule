"""Lower a pressure-guided dataflow graph inside four archived Q4 reductions."""

import json
from functools import lru_cache

from ironmule import fragment_schedule as dag
from ironmule._experience_store import sha

from . import dream_pipeline440 as base
from .dream_match import need

MARKER = "IRONMULE_FRAGMENTS469_OFFLINE"
PARENTS = ("j16p0", "j16x0", "j16p4", "j16x4")
TREATMENTS = ("b", "d", "e", "w", "v")
ARMS = tuple(t + k for k in PARENTS for t in TREATMENTS)
CPU = tuple(k for k in ARMS if k[0] in "bdw")
once = base.once
PRESSURE = "4a85f0000bdfcbab1d2d9493b344d2ba66950071ee8292bd0679e3950fc8a675"
ORIGINAL = "e1fc9c266b4fa8b5dc8ef5f06cc49871debe4310c2533c726f86b247ef19c1c2"
PARENT = "13b059fa168fc076317efc3acd9d7f456f25a0d01e828c897d2265933b7a5fd7"
START = "        // One ldmatrix supplies"
BOUND = "__launch_bounds__(256, 1)"
CONTROL = "__launch_bounds__(256, 2)"


def ancestor(arm):
    need(type(arm) is str and arm in ARMS, "unbound kernel")
    return arm[1:]


def path(arm):
    return base.path(ancestor(arm))


def name(arm):
    ancestor(arm)
    return "im_frag469_" + arm


def symbol(arm):
    parent = ancestor(arm)
    old = base.name(parent)
    new = name(arm)
    return once(base.symbol(parent), str(len(old)) + old, str(len(new)) + new)


def cpu_control(arm):
    parent = ancestor(arm)
    return {"e": "d", "v": "w"}.get(arm[0], arm[0]) + parent


def flags(arm):
    ancestor(arm)
    return arm[0] in "bev", arm[0] in "wv", arm[0] != "b"


@lru_cache(maxsize=4)
def _solve(prior, parent):
    need(
        type(prior) is bytes and sha(prior) == PRESSURE and parent in PARENTS,
        "unbound observation",
    )
    facts = json.loads(prior)["arms"][parent]
    weights = dag.from_pressure(facts)
    return weights, dag.solve(weights)


def order(prior, arm):
    _, (steps, *_) = _solve(prior, ancestor(arm))
    return steps if flags(arm)[2] else dag.BASELINE


def recipe(raw):
    need(sha(raw["lesson467.json"]) == PARENT, "wrong lesson")
    prior = raw["before468.json"]
    lesson = json.loads(raw["lesson467.json"])
    need(
        not lesson["device_execution"]
        and not lesson["adopt"]
        and lesson["required"]
        == "isolate_fragment_lifetimes_and_check_j16_residency_before_proposing_any_run",
        "off target",
    )
    search = {}
    for parent in PARENTS:
        weights, (steps, peak, area, ways, ties, states) = _solve(prior, parent)
        old_peak, old_area, _ = dag.assess(dag.BASELINE, weights)
        need(
            steps != dag.BASELINE and peak < old_peak and dag.window() == 2,
            "no distinct treatment",
        )
        search[parent] = {
            "peak": peak,
            "weighted_word_sites": area,
            "old_peak": old_peak,
            "old_weighted_word_sites": old_area,
            "order": list(steps),
            "ties": ties,
            "legal_orders": ways,
            "states": states,
            "weights": [weights.matrix, weights.converted],
            "window": dag.window(),
        }
    trials = {}
    for arm in ARMS:
        bound, rolled, changed = flags(arm)
        parent = ancestor(arm)
        trials[arm] = {
            "parent": parent,
            "bound": 2 if bound else 1,
            "symbol": symbol(arm),
            "shared_bytes": path(arm).allocation,
            "window": dag.window() if rolled else 4,
            "schedule": changed,
            "steps": list(order(prior, arm)),
            "cpu": cpu_control(arm),
            "direct": parent[:-1] + "0",
            "forecast": {
                "reduced_allocation": arm[0] in "bd",
                "reduced_peak": arm[0] in "dw",
                "two_blocks": arm[0] in "ewv",
                "extra_reduction_work": rolled,
                "extra_reads": False,
                "spills": False,
                "overlap_preserved": True,
            },
        }
    return {
        "order": list(ARMS),
        "hosts": list(CPU),
        "search": search,
        "trials": trials,
        "observation": PRESSURE,
        "lesson": PARENT,
        "qualified": False,
        "device_execution": False,
        "launch_authorized": False,
        "service_gain": None,
    }


def extract(text):
    i = text.rindex(START)
    j = (
        text.index(
            "\n        }\n",
            text.index("// The warp supplied both coefficient rows.", i),
        )
        + 11
    )
    code = text[i:j]
    need(
        sha(code.encode("ascii")) == ORIGINAL and text.count(code) == 1,
        "unknown reduction",
    )
    return code


def statement(step, windowed):
    need(step in dag.NAMES and type(windowed) is bool, "unknown expression")
    if step == "x":
        return """            int packed[4];
            const int *p = tile_x+im275_fragment(threadIdx.y, threadIdx.x, pair);
            asm volatile("ldmatrix.sync.aligned.m8n8.x4.b16 {%0, %1, %2, %3}, [%4];"
                  : "=r"(packed[0]), "=r"(packed[1]), "=r"(packed[2]), "=r"(packed[3])
                  : "l"(p) : "memory");
            const unsigned lane=threadIdx.x;
            const unsigned v411=((lane & 24) >> 3) | ((lane & 7) << 2);
"""
    if step.startswith("r"):
        p = int(step[1])
        return f"""            int right469_{p}[4];
            {{
                const unsigned i411=576*(pair/2)+288*{p}+4+16*(pair%2)+36*(v411/4)+4*(v411%4);
                const unsigned right=static_cast<unsigned>(__cvta_generic_to_shared(tile_y+i411));
                asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {{%0, %1, %2, %3}}, [%4];"
                      : "=r"(right469_{p}[0]), "=r"(right469_{p}[1]), "=r"(right469_{p}[2]), "=r"(right469_{p}[3])
                      : "r"(right) : "memory");
            }}
"""
    h = int(step[1])
    if step.startswith("a"):
        return f"""            tile<16,8,int> left469_{h};
#pragma unroll
            for (int l=0; l<4; ++l) left469_{h}.x[l]=im275_expand(packed[l], {h});
"""
    if step.startswith("g"):
        index = f"2*local469+{h}" if windowed else "g & 3"
        return f"""            float2 factor469_{h}[2];
            {{
                const int g=2*pair+{h};
                factor469_{h}[0]=__half22float2(__shfl_sync(0xffffffffu, kept433[{index}], im433_owner(threadIdx.x,0,g), 32));
                factor469_{h}[1]=__half22float2(__shfl_sync(0xffffffffu, kept433[{index}], im433_owner(threadIdx.x,1,g), 32));
            }}
"""
    p = int(step[2])
    if step.startswith("c"):
        return f"""            tile<16,8,int> dot469_{h}{p};
            {{
                tile<8,8,int> B;
                B.x[0]=right469_{p}[{2 * h}]; B.x[1]=right469_{p}[{2 * h + 1}];
                mma(dot469_{h}{p},left469_{h},B);
            }}
"""
    need(step.startswith("u"), "bad operator")
    return f"""            {{
                const int g=2*pair+{h};
                const int * slab = tile_y+576*(g/4)+288*{p};
#pragma unroll
                for (int l=0; l<4; ++l) {{
                    const int j = tile<16,8,int>::get_j(l);
                    const float2 dm=factor469_{h}[l/2];
                    const float2 ds=__half22float2(((const half2 *)slab)[36*j+g%4]);
                    sum[{4 * p}+l] += dm.x*ds.x*dot469_{h}{p}.x[l];
                    sum[{4 * p}+l] += dm.y*ds.y;
                }}
            }}
"""


def bounds(rolled):
    if rolled:
        need(dag.window() == 2, "unknown period")
        return (
            """#pragma unroll 1
        for (int window469=0; window469<2; ++window469) {
#pragma unroll
        for (int local469=0; local469<2; ++local469) {
            const int pair=2*window469+local469;
""",
            "        }\n        }\n",
        )
    return (
        "#pragma unroll\n        for (int pair=0; pair<4; ++pair) {\n",
        "        }\n",
    )


def lower(source, arm, prior):
    ancestor_name = base.name(ancestor(arm))
    bound, rolled, changed = flags(arm)
    need(type(source) is bytes and source.isascii(), "invalid precursor")
    before = source.decode("ascii")
    need(
        before.count(ancestor_name) == before.count(base.MARKER) == 2
        and before.count(BOUND) == 1
        and "469_" not in before
        and before.count("row_stride == 8,") == 1
        and before.count("live, 0, row_stride);") == 1,
        "caller changed",
    )
    old = extract(before)
    steps = order(prior, arm)
    if changed:
        prefix, suffix = bounds(rolled)
        new = prefix + "".join(statement(k, rolled) for k in steps) + suffix
        before = once(before, old, new)
    if bound:
        before = once(before, BOUND, CONTROL)
    code = before.replace(base.MARKER, MARKER).replace(ancestor_name, name(arm))
    need(
        code.count(name(arm)) == 2
        and code.count(MARKER) == 2
        and code.count("cp.async.wait_group 0;") == 1
        and code.count("im440_issue(") == 2 + int(path(arm).prefetched),
        "launch drift",
    )
    return code.encode("ascii")
