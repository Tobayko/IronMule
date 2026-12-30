"""Emit an unrolled weight-copy program from proven address equalities.

The only accepted input is the frozen V552 reader family. This compiler
does not run, load or install any of its output.
"""

from functools import lru_cache

from ironmule import expert_packets as solver
from ironmule._experience_store import encode, sha

from . import dream_address540_cuda as folder
from .dream_match import need

synth = folder.parent
g = synth.g
DIAGNOSIS = "0655cac65be11c0507d8685eee99de78b4f8b1ce62ff533f6247c98efff71377"
FAMILY = "d4115f0f5f751a82ed11afffca3509720cb68d32d886e4d44658e83164c67d31"
PROTOCOL = "a8d0d6458c8b8957aae04e575c6f85700094666fd56617e3ddc7659562ceadc7"
SPATIAL = "    return tid/8 + 32*step;"
BODY = """            const int r=im275_writer_row(tid, step);
            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(
                x,x_gate,offset_x+kb0,r,stride_row_x);
            const auto *from=p->qs+16*(tid%8);
            int *to=tile_x+im275_q(r, tid%8);
            const unsigned shared=static_cast<unsigned>(__cvta_generic_to_shared(to));"""
READ = folder.challenge.READ
KIND = "template<int odd554>\n"


def proposal(diagnosis, prior, protocol):
    need(
        sha(encode(diagnosis) + b"\n") == DIAGNOSIS
        and sha(encode(prior) + b"\n") == FAMILY
        and sha(protocol) == PROTOCOL,
        "unknown work distribution",
    )
    decision = solver.plan(diagnosis["all"])
    need(
        decision["next"] == "factor_weight_packets"
        and decision["threshold"] == [5, 4]
        and len(decision["layouts"]) == 8
        and len(prior["units"]["4"]["arms"]) == 8,
        "no eligible residual",
    )
    return decision | {
        "arms": prior["units"]["4"]["arms"],
        "protocol": PROTOCOL,
        "control": "4",
        "diagnosis": DIAGNOSIS,
    }


@lru_cache(maxsize=6, typed=True)
def compose(paired, option):
    need(
        type(paired) is bool
        and type(option) is str
        and option in (("3",) if paired else ("1", "2", "3")),
        "unrecognized packet option",
    )
    layout = solver.Layout(tile=32 if paired else 64)
    relation = solver.discover(layout, bool(int(option) & 1), bool(int(option) & 2))
    proof = solver.verify(layout, relation)
    n = len(relation) // 2
    need(
        proof["packets_checked"] == 16777216
        and proof["max_byte"] == 150994943
        and n == (2 if paired else 4)
        and proof["anchors"] < 2 * n,
        "not a full layer",
    )
    fragments = []
    for step in range(n):
        low, high = relation[step], relation[n + step]
        need(
            low.half == 0
            and high.row == low.row
            and high.offset - low.offset == (1 - high.half) * layout.width,
            "nonuniform depth",
        )
        delta = high.offset - low.offset
        k = "(kb0-odd554)" if delta else "kb0"
        # Preserve the shared target of the original step, regardless
        # of the global source used as anchor.
        block = BODY.replace("tid, step", "tid, " + str(step)).replace(
            "offset_x+kb0,r,", f"offset_x+{k},im275_writer_row(tid, {low.row}),"
        )
        val = str(low.offset) + (f"+odd554*{delta}" if delta else "")
        fetch = (
            READ
            if val == "0"
            else READ.replace("[%1]", "[%1+%2]").replace(
                '"l"(from)', f'"l"(from), "n"({val})'
            )
        )
        need(
            block.count("im275_writer_row(") == 2
            and block.count("im275_q(r, tid%8)") == 1,
            "missing address",
        )
        fragments.append(
            "        {\n" + block + "\n            " + fetch + "\n        }\n"
        )
    return "".join(fragments)


def edit(text, paired, option):
    call = synth.lift.ISSUE[int(paired)]
    name = "im480_issue" if paired else "im440_issue"
    prefix = "IM275_FN void " + name + "("
    n = 2 if paired else 4
    loop = (
        "#pragma unroll\n        for (int step=0; step<"
        + str(n)
        + "; ++step) {\n"
        + BODY
        + "\n            "
        + READ
        + "\n        }\n"
    )
    need(
        text.count(prefix) == 1
        and text.count(call) == 2
        and text.count(loop) == 1
        and text.count(SPATIAL) == 1
        and text.index(prefix) < text.index(loop) < text.index(call)
        and text[text.index(loop) + len(loop) :].startswith(synth.COMMIT),
        "copy contract",
    )
    body = compose(paired, option)
    # Bind odd to the real K position only if the generated expression
    # actually depends on it.
    # A pair can be an exact prefix of a four-row single program.
    # Include the following commit so reversal identifies only this region.
    edits = [(loop + synth.COMMIT, body + synth.COMMIT)]
    if "odd554" in body:
        edits.append((prefix, KIND + prefix))
        for half in range(2):
            at = text.index(call) if half == 0 else text.rindex(call)
            start = text.rindex("        const int kb0=", 0, at)
            area = text[start : at + len(call)]
            need(
                area.startswith(f"        const int kb0=index459+{half};")
                and area.count(call) == 1
                and (synth.lift.READ in area or synth.RELATIVE in area),
                "unbound half",
            )
            edits.append(
                (area, g.CHANGE(area, call, call.replace(name, name + f"<{half}>")))
            )
    revised = text
    for old, new in edits:
        revised = g.CHANGE(revised, old, new)
    check = revised
    for old, new in reversed(edits):
        check = g.CHANGE(check, new, old)
    need(
        check == text
        and revised.count("cp.async.") == text.count("cp.async.") + n - 1
        and revised.count("asm volatile(") == text.count("asm volatile(") + n - 1
        and revised.count(synth.COMMIT) == text.count(synth.COMMIT),
        "unexpected copy edits",
    )
    return revised


def lower(source, pin, choice):
    need(
        type(source) is bytes
        and sha(source) == pin["full"]
        and set(choice) == {"single", "pair"}
        and source.count(b"odd554") == 0,
        "unknown ancestor",
    )
    text = source.decode()
    for path in ("single", "pair"):
        option = choice[path]
        if option != "0":
            text = edit(text, path == "pair", option)
    return text.encode()


def controls(ancestors, base, prior):
    need(
        sha(encode(base) + b"\n") == folder.BUNDLE
        and sha(encode(prior) + b"\n") == FAMILY,
        "wrong family",
    )
    exp, _ = synth.search.synthesize()
    result = {}
    for name in prior["units"]["4"]["arms"]:
        action, header, pin = ancestors[name]
        adj = folder.prune.lower(header, action, pin, 2, exp)
        original = folder.lower(
            adj, base["entries"]["2"][name], prior["plan"]["hypotheses"][4]
        )
        need(
            sha(original) == prior["entries"]["4"][name]["full"] and name == action.key,
            "incorrect parent",
        )
        result[name] = (original, action)
    return result


def wrap(source, action):
    return synth.wrap(source, action).replace(
        "_z495" + action.program.key, "_z533" + action.key
    )


def prepare(stock, raw, ancestors, base, prior, diagnosis, protocol):
    plan = proposal(diagnosis, prior, protocol)
    previous = controls(ancestors, base, prior)
    recipe = g.base.compile_steps(raw, False)
    key = g.base.INSTANTIATION
    need(
        sha(encode(recipe)) == prior["recipe"] and sha(stock[key]) == g.g.UNIT,
        "unexpected production configuration",
    )
    batches, entries, units = {}, {}, {}
    for i, choice in enumerate(plan["layouts"]):
        arm = str(i)
        entries[arm] = {}
        parts = []
        for name, (original, action) in previous.items():
            parent = prior["entries"]["4"][name]
            content = lower(original, parent, choice)
            stub = wrap(content, action)
            if i == 0:
                need(
                    content == original and sha(stub.encode()) == parent["stub"],
                    "drift",
                )
            parts.append(stub)
            entries[arm][name] = {
                "name": parent["name"],
                "full": sha(content),
                "previous": parent["full"],
                "stub": sha(stub.encode()),
            }
        code = g.CHANGE(
            stock[key].decode(), "DECL_MMQ_CASE(GGML_TYPE_Q4_K);", "\n".join(parts)
        )
        need(
            code.count("<<<") == 8
            and all(code.count(x["name"]) == 2 for x in entries[arm].values()),
            "replaced dispatch",
        )
        src = code.encode()
        inputs = stock | {key: src}
        units[arm] = {
            "source": sha(src),
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "arms": plan["arms"],
        }
        batches[arm] = inputs, recipe
    need(
        units["0"] == prior["units"]["4"]
        and len({r["full"] for v in entries.values() for r in v.values()}) == 64,
        "missing control or duplicate intervention",
    )
    return batches, {
        "entries": entries,
        "units": units,
        "previous": FAMILY,
        "plan": plan,
        "recipe": prior["recipe"],
        "shared_bytes": 18720,
        "toolchain": synth.screen.TOOLCHAIN,
        "device": False,
        "service": False,
        "grant": False,
    }
