"""Static numerical, memory and output obligations for the SM86 exchange.

All measurements here concern artifacts. The finite store model adds
coverage to the archived controls, never to an elapsed GPU clock.
"""

from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_warp435_fold as fold
from . import dream_warp435_receipts as evidence
from . import dream_warp436_delivery as path
from .dream_match import need

links = fold.links
memory = links.memory
m = links.m
prior = evidence.prior
gen = evidence.gen
policy = gen.planner
get = evidence.get
plain = evidence.unpack
same = evidence.same
PARENTS = policy.PARENTS
CONTROLS = {
    k: policy.parent.PINS[k]
    for arm in PARENTS
    for k in ("entry-" + arm + ".z", "sass-" + arm + ".z", "asm-" + arm + ".json")
}


def config(raw, design, arm):
    original = arm in PARENTS
    spec = None if original else design["cases"][arm]
    base = arm if original else spec["base"]
    c = get(raw, "policy417")["cases"][base]
    links._block(c)
    order = c["row_order"]
    if spec is not None:
        schedule = policy.exchange.Schedule(tuple(spec["owner"]))
        order = [schedule.row(2 * i) for i in range(16)]
        need(
            all(schedule.row(2 * i + 1) == order[i] for i in range(16))
            and spec["rhs"] == c["rhs"]
            and spec["pitch"] == 52,
            "mixed producer",
        )
    return (
        c | {"row_order": order},
        ("shared_float2" if original else spec["mode"]),
        base,
    )


def image(raw, arm, c):
    meta = get(raw, "asm-" + arm)["image"]
    symbol = (gen.old if arm in PARENTS else gen).symbol(arm)
    params = plain(raw["entry-" + arm + ".z"])
    machine = plain(raw["sass-" + arm + ".z"])
    need(
        meta["section"] == symbol
        and meta["unchanged"] == 128
        and meta["entry"] == sha(params)
        and params.startswith(b".entry " + symbol[6:].encode() + b"(")
        and type(meta["registers"]) is int
        and 0 < meta["registers"] <= 255,
        "wrong CUDA image",
    )
    prior.cross.launch(params, 1)
    need(
        params.count(b"mma.sync.") == 8
        and params.count(b"ldmatrix.") == 4 + c["rhs_matrix"]
        and params.count(b"cp.async.cg") == 5
        and params.count(b"cp.async.commit") == 1
        and params.count(b"cp.async.wait") == 1
        and machine.endswith(b"\n")
        and b"\r" not in machine
        and machine.count(b"\n") == 1 + meta["bytes"] // 8,
        "signature drift",
    )
    code = m.parse(machine, meta)
    start, barrier, retired, last = links.boundaries(code)
    ops = Counter(op.split(".")[0] for _, op, _ in code)
    loop = code[start : last + 1]
    core = Counter(o for p, o, t in loop if p != "@!PT")
    pre = Counter(o for p, o, t in code[start:barrier] if p != "@!PT")
    stats = {
        "code": meta["code"],
        "registers": meta["registers"],
        "entry": meta["entry"],
        "loop_sites": len(loop),
        "instructions": len(code),
        "before": barrier - start,
        "after_retirement": last - 2 - retired,
        "shared_bytes": c["shared_bytes"],
        "local_stores": ops["STL"],
        "local_loads": ops["LDL"],
        "shuffle_sites": ops["SHFL"],
        "producer_conversions": pre[m.HALF],
        "consumer_conversions": core[m.HALF] - pre[m.HALF],
        "matrix_loads": core[m.LD],
        "scalar_loads": core["LDS"],
        "forks": core["BRA"] - 1,
        "ptx_local": b".local" in params,
        "unresolved": [],
        "dynamic_execution": False,
        "qualified": False,
        "elapsed_ns": None,
    }
    if ops["STL"] or ops["LDL"] or stats["ptx_local"]:
        stats["unresolved"].append("local_memory")
    if stats["forks"] or any(ops[k] for k in ("ATOM", "RED", "TRAP")):
        stats["unresolved"].append("foreign_control_or_side_effect")
    return code, stats


def _check_loop(v, c):
    memory.branches(v, c)
    body = v.code[v.start : v.last + 1]
    pre = Counter(o for p, o, _ in v.code[v.start : v.first] if p != "@!PT")
    ops = Counter(o for p, o, _ in body if p != "@!PT")
    need(
        ops[m.COPY] == 5
        and ops["LDGDEPBAR"] == ops["DEPBAR.LE"] == 1
        and ops[m.BAR] == 2
        and pre["LDG.E.128"] == ops["LDG.E.128"] == 1
        and ops["HMUL2"] == 5
        and ops["I2F.F16"] == 8
        and ops["PRMT"] == 5
        and (pre["HMUL2"], pre["I2F.F16"], pre["PRMT"])
        == ((0, 0, 0) if ops[links.INDEX] else (5, 8, 5))
        and ops[m.LD] == 4 + c["rhs_matrix"]
        and ops["LDS"] == c["rhs_scalar"]
        and all(
            op == "LDS" and t == ["RZ", "[RZ]"] for p, op, t in body if p == "@!PT"
        ),
        "unrecognized physical terms",
    )
    need(
        all(
            o.split(".")[0] not in ("STL", "LDL", "ATOM", "RED", "TRAP")
            for _, o, _ in v.code
        ),
        "unsupported machine effects",
    )


def calculation(code, c, mode):
    v = links.Addresses(code)
    _check_loop(v, c)
    routes, cost = links.index_cost(code)
    if mode == "shared_float2":
        original = fold.parent.analyze(code, c)
        result = fold.shared(code, c)
        writes = memory.shared_writes(v, c)
        reads = memory.shared_reads(v, c)
        bits = original["coefficient_bits"]
        same(bits, sha(encode(fold.wires._reference())))
        need(
            not routes and len(writes) == 7 and original["store_sites"] == 7,
            "missing shared transfer",
        )
    else:
        wires = fold.wires.Channels(c["row_order"], mode)
        writes = links.copies(v, c)
        reads = links.reads(v, c)
        producer = fold.scale.Delayed(v)
        result = fold.Fold(v, reads, routes, producer, wires).finish()
        bits = result["channels"]["coefficient_bits"]
        need(
            result["channels"]["logical_sources"] == 4 and len(writes) == 5,
            "incomplete register transfer",
        )
    density = memory.density(v, reads, writes, c)
    audit = {
        **result,
        "coefficient_bits": bits,
        "index_sites": cost,
        "bank_model": density,
        "shared_waves": sum(x["waves"] for x in density.values()),
        "extra_bank_rounds": sum(x["extra_bank_rounds"] for x in density.values()),
        "store_sites": len(writes),
        "operand_bindings": len(reads),
    }
    return audit, (v, c, writes, result["result_registers"], routes)


def one(raw, design, arm):
    c, mode, base = config(raw, design, arm)
    code, row = image(raw, arm, c)
    peer = get(raw, "attest421")["study"]["second"]["images"][base]
    if row["unresolved"]:
        return row
    facts, body = calculation(code, c, mode)
    need(
        len(body[-1]) == row["shuffle_sites"]
        and facts["coefficient_bits"] == peer["coefficient_bits"]
        and facts["sum_order"] == peer["sum_order"]
        and facts["coordinates"] == 4
        and facts["terms"] == 32
        and row["matrix_loads"] == peer["matrix_loads"]
        and row["shared_bytes"] == peer["shared_bytes"],
        "different matrix arithmetic",
    )
    if arm in PARENTS:
        need(
            all(
                (row | facts)[k] == peer[k]
                for k in (
                    "code",
                    "entry",
                    "registers",
                    "loop_sites",
                    "shared_waves",
                    "bank_model",
                    "mma_issue",
                )
            ),
            "irreproducible control",
        )
    original = path.Output(*body, bounded=False).execute()
    holdout = path.Output(*body, bounded=True).execute()
    need(
        original["elements"] == 6912
        and holdout["elements"] == 20736
        and original["headers"] == 49152
        and holdout["headers"] == 147456,
        "incomplete terminal replay",
    )
    return (
        row
        | facts
        | {
            "mode": mode,
            "old_addresses": original,
            "other_addresses": holdout,
            "global_addresses_proven": False,
            "numerical_device_result": None,
        }
    )
