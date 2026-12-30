"""Eliminate an address intermediate that was outside the copy helper."""

from ironmule import expert_activation as space
from ironmule._experience_store import encode, sha

from . import dream_frontier574_cuda as first
from .dream_match import need

g = first.g
code = first.code
PINS = (
    "0944e5f01b758e214e5dc21320f1ea1b423a536b2a57c3dc800190790c750877",
    "ea328252ae998850f18e47ad10e5fc3d0726a077406ca57e440683396c33144e",
    "cfd57b670044702d3d4164122ed3cc8611fb9a84c37b303c5070c6e70e73e48d",
    "dbc22058836041023f03e181b0793a27c4a2e885b4c0cdd6089242613cd80049",
    "1b6a9a74e61ef6269d0cc13461c999af0a3c91344fc1d7e2e7846321106de57c",
)


def select(plan, scores):
    """Collapse units only after matching every observed arm within sign."""
    rows = scores["by_cell"]
    chosen = []
    for sign in (False, True):
        variants = [
            (v["unit"], str(i))
            for i, v in enumerate(plan["variants"])
            if v and v["unsigned"] is sign and not v["lane"]
        ]
        need(sorted(u for u, _ in variants) == [1, 2, 4], "incomplete factor")
        group = min(variants)[1]
        for arm in plan["arms"]:
            matches = [rows[i + arm] for _, i in variants]
            fields = ("pair_sites", "single_sites", "pressure")
            need(
                len({tuple(m["metrics"][k] for k in fields) for m in matches}) == 1
                and all(
                    rows["0" + arm]["metrics"]["pair_sites"]
                    - m["metrics"]["pair_sites"]
                    == 2
                    for m in matches
                ),
                "nonuniform contraction",
            )
        chosen.append(group)
    return chosen


def bound():
    """Depth, row and mask contributions are monotone in the base column."""
    proof = space.proof()
    # Check every column at the maximum stride for each live width
    # and both encodings of the anchor, with the largest packet in
    # the last plane. The invalid second-panel copy uses the same base.
    covered = 0
    peak = 0
    for other in range(1, 9):
        for first_col in range(space.END - 8 - other + 1):
            for anchor in (first_col, first_col + 8):
                col = anchor - (8 if anchor != first_col else 0)
                offset = col * 36
                plane = 15 * space.END * 36
                end = plane + offset + (8 + other) * 36
                need(
                    0 <= col == first_col and 0 <= offset <= plane and 4 * end < 2**31,
                    "out of range",
                )
                peak = max(peak, 4 * end)
                covered += 1
    need(peak == proof["upper_byte_exclusive"], "missed endpoint")
    return proof | {"anchor_cases": covered, "maximum": peak - 1}


def proposal(design, census, scores, verdict, protocol):
    need(
        tuple(sha(encode(v) + b"\n") for v in (design, census, scores, verdict))
        + (sha(protocol),)
        == PINS
        and verdict["proof"] == sha(encode(scores))
        and not scores["eligible"]
        and not scores["predict"]["signed_supported"]
        and not scores["predict"]["pack_supported"],
        "unverified parent",
    )
    p = design["plan"]
    choices = select(p, scores)
    need(
        all(
            scores["by_cell"][k]["image"] == v["body"]["code"]
            for k, v in census.items()
        ),
        "foreign labels",
    )
    return p | {
        "inputs": list(PINS),
        "next": "fold_remaining_base",
        "variants": choices,
        "proof": bound(),
    }


def edits(form):
    need(
        type(form) is space.Index and form.unit == 1 and not form.lane,
        "unsupported column",
    )
    before = form.expression()
    need(before.startswith("y+1*(") and before.count("y+") == 1, "unknown expression")
    return (
        ("x, gate, x480, y+low480*36, im_dst,", "x, gate, x480, y, low480, im_dst,", 1),
        (
            "im480_process(\n        const char * __restrict__ x, const char * __restrict__ x_gate, const int offset_x, const int * __restrict__ y,",
            "im480_process(\n        const char * __restrict__ x, const char * __restrict__ x_gate, const int offset_x, const int * __restrict__ y, const int origin577,",
            1,
        ),
        (
            "im480_issue(x,x_gate,offset_x,y,ncols_y,",
            "im480_issue(x,x_gate,offset_x,y,origin577,ncols_y,",
            2,
        ),
        (
            "int ncols_y, int other, int stride_row_x, int kb0, int *tile_y)",
            "int origin577, int ncols_y, int other, int stride_row_x, int kb0, int *tile_y)",
            1,
        ),
        (before, "y+(origin577*36+" + before[2:] + ")", 1),
    )


def lower(source, pin, form):
    text = source.decode()
    need(
        sha(source) == pin["full"]
        and "origin577" not in text
        and "const int low480=im480_low(tile.col_low,code480);" in text,
        "unverified header",
    )
    part = edits(form)
    changed = text
    for old, new, count in part:
        changed = g.CHANGE(changed, old, new, count)
    restored = changed
    for old, new, count in reversed(part):
        restored = g.CHANGE(restored, new, old, count)
    need(changed.count("origin577") == 5 and restored == text, "unrelated edit")
    return changed.encode()


def prepare(stock, raw, parents, design, census, scores, verdict, protocol):
    plan = proposal(design, census, scores, verdict, protocol)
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
            action, original, ancestor = parents[name]
            parent = design["entries"][choice][name]
            before = first.lower(
                original, ancestor, design["plan"]["variants"][int(choice)]
            )
            need(sha(before) == parent["full"], "wrong treatment")
            content = lower(
                before, parent, space.Index(**design["plan"]["variants"][int(choice)])
            )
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
        len({r["full"] for v in entries.values() for r in v.values()} - already) == 16,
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
