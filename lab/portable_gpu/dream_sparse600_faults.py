"""Eight fixed negative interventions on the isolated source witness only.

All introduced address errors are in bounds. Count an address fault only
at its exact observer, never for a crash, sanitizer error or timeout.
The numerical mutations must finish and expose wrong answer bits.
"""

from ironmule import expert_warp_packets as warp
from ironmule._experience_store import sha

from . import dream_sparse600_host as host
from . import dream_sparse600_reference as reference
from .dream_match import need

FAULTS = (
    ("header_row", "head599_0(r0),expect0", "head599_0(r0^1),expect0"),
    ("nibble", "4u*(g%2)", "4u*(1-g%2)"),
    (
        "dot_rounding",
        "__fmaf_rn(product,static_cast<float>(total),sum)",
        "(__fmul_rn(product,static_cast<float>(total))+sum)",
    ),
    ("activation", "4*(lane-9*half_block)", "4*((lane-9*half_block+1)%9)"),
    ("gate_up", "op,sum1,sum0,limit", "op,sum0,sum1,limit"),
    ("weight_bank", "((r&64)?gate:x)", "((r&64)?x:gate)"),
    ("duplicate_store", "dst[ids[column]*512+r0]", "dst[ids[column]*512+(r0&62)]"),
    ("bias_sign", "__fmaf_rn(dm.y,meta.y,sum)", "__fmaf_rn(-dm.y,meta.y,sum)"),
)
DETECT = {
    0: "fetched[slot]==static_cast<unsigned>(1+9*plane_row+packet)",
    3: "0<=which && which<16*ncols && src==activation+36*which+4*(lane%9)",
    5: "src==weights[logical]+source && !(reinterpret_cast<uintptr_t>(src)&15)",
    6: "written || !std::isfinite(v.x) || !std::isfinite(v.y)",
}


def _observers(value):
    # This separate binary has diagnostic exits only for four specified
    # observer failures. The positive binary always aborts on these.
    note = r"""
[[noreturn]] static void report(unsigned code) {
    const unsigned message[2]={0x36304649u,code};
    if(std::fwrite(message,1,sizeof(message),stdout)!=sizeof(message) ||
       std::fflush(stdout)!=0) std::abort();
    std::exit(0);
}
"""
    value = host.change(value, "struct Answer {", note + "struct Answer {")
    for i, expression in DETECT.items():
        if i == 6:
            before = f"if({expression}) std::abort();"
            after = "if(written) report(6u); if(!std::isfinite(v.x) || !std::isfinite(v.y)) std::abort();"
            # Keep each guard on its own line for -Wmisleading-indentation.
            after = after.replace("; if", ";\n        if")
        else:
            before = f"require({expression});"
            after = f"if(!({expression})) report({i}u);"
        value = host.change(value, before, after)
    return value


def source():
    clean, proof = host.source()
    text = _observers(clean.decode())
    interventions = {}
    for i, (p, (label, before, after)) in enumerate(
        zip(warp.programs(), FAULTS, strict=True)
    ):
        pristine = host.observe(p)
        edited = host.change(pristine, before, after)
        need(
            p.key == str(i)
            and before != after
            and proof[p.key]["host"] == sha(pristine.encode()),
            "unaligned fault",
        )
        text = host.change(text, pristine, edited)
        interventions[p.key] = {
            "label": label,
            "original": proof[p.key]["host"],
            "mutation": sha(edited.encode()),
            "trap": i in DETECT,
        }
    return text.encode(), interventions


def panel(cases, answers, raw):
    from struct import pack

    forecast = reference.plan(cases, answers, raw)
    need(forecast["mask"] == 255 and len(cases) == 12, "wrong contrast")
    by_arm = {}
    for i in range(8):
        mask = 1 << i
        data = raw[:8] + pack("<I", mask) + raw[12:]
        bill = reference.plan(cases, answers, data)
        by_arm[str(i)] = {
            "name": FAULTS[i][0],
            "mask": mask,
            "input": bill["input"],
            "marker": pack("<II", 0x36304649, i).hex() if i in DETECT else None,
            "words": 0 if i in DETECT else bill["words"],
            "truth": bill["output"],
        }
    need(len({p["input"] for p in by_arm.values()}) == 8, "aliased control input")
    return by_arm


def verify(control, expected, actual):
    import numpy as np

    need(
        type(control) is dict
        and type(expected) is bytes
        and type(actual) is bytes
        and sha(expected) == control["truth"],
        "different comparative response",
    )
    (i,) = reference.order(control["mask"])
    need(
        control["name"] == FAULTS[i][0]
        and (control["marker"] is not None) == (i in DETECT),
        "changed fault channel",
    )
    if i in DETECT:
        from struct import pack

        need(
            actual == pack("<II", 0x36304649, i)
            and actual.hex() == control["marker"]
            and control["words"] == 0,
            "wrong or late detector",
        )
        return {"observer": i, "changes": None, "response": sha(actual)}
    need(
        4 * control["words"] == len(expected) == len(actual) > 0
        and np.isfinite(np.frombuffer(actual, "<f4")).all(),
        "no numerical evidence",
    )
    changes = int(
        np.count_nonzero(np.frombuffer(actual, "<u4") != np.frombuffer(expected, "<u4"))
    )
    need(changes > 0, "missed numerical control")
    return {"observer": None, "changes": changes, "response": sha(actual)}
