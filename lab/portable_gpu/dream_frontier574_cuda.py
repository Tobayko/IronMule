"""Lower a paired J8 operand into one proven packed offset at a time."""

from dataclasses import asdict

from ironmule import expert_activation as space
from ironmule import expert_seam_cost as seam
from ironmule._experience_store import encode, sha

from . import dream_frontier572_plan as forecast
from . import dream_packets560_cuda as origin
from .dream_match import need

g = origin.g
code = origin.code
PINS = (
    "2b1bcc3dcb89d57126aa21e0cf128196161c93457be648ec92d31f9effd0799f",
    "7bfc16481a59ede7ba50606c8752474a30e2b6d8526968af09ca50597609a774",
    "8de312acb6d38e05ebd9a1a02206bf89eed8520a3dad48e97d363c258d96456b",
    "d4c897fa2404702351a4d5e732b4e6d26342e2485b962dbe51e843ff0bf7eddb",
    "6942f8d9adb136ccc05a2a69682c84fb28cc6f115c053bfde809ce6d47a38848",
)
OLD = "y+ncols_y*(2*kb0+part)*36+(valid?im480_from(panel,col):0)"


def proposal(design, score, results, points, protocol, current, earlier):
    need(
        tuple(sha(encode(t) + b"\n") for t in (design, score, results, points))
        + (sha(protocol),)
        == PINS
        and not any(results[k] for k in ("adopt", "device", "paid", "g2")),
        "unrecognized intervention",
    )
    curve = forecast.model(current, earlier)[0]
    target = seam.target(curve)
    hits = [v for v in points if v["sites_required"] == target.sites]
    need(
        target.sites > 0
        and len(points) == 159
        and len(hits) == 3
        and score["winner"] == "0x_pg9"
        and all(
            h["issued_vs531"] == target.witness
            and h["votes"]["pairs"] == 8
            and not h["votes"]["singles"]
            for h in hits
        ),
        "unsupported target",
    )
    options = [None] + [asdict(f) for f in space.catalogue()]
    return {
        "next": "fold_activation_offset",
        "arms": design["plan"]["arms"],
        "proof": space.proof(),
        "target": asdict(target),
        "witness": [x["identity"]["index"] for x in hits],
        "baseline": score["by_cell"][score["winner"]]["metrics"],
        "variants": options,
        "inputs": list(PINS),
        "device": False,
        "grant": False,
        "service": False,
        "g2": False,
        "ttft": None,
    }


def lower(source, pin, variant):
    need(sha(source) == pin["full"], "stale reader")
    text = source.decode()
    need(
        text.count(OLD) == 1
        and text.index("IM275_FN void im480_issue(")
        < text.index(OLD)
        < text.index("int *target=tile_y+im480_right(panel,part,col);")
        and all(
            piece in text
            for piece in (
                "J == 8 && row_stride == 8",
                "args.ncols_y == args.ncols_dst",
                "args.ncols_dst >= 16 && args.ncols_dst <= 2048",
                "args.stride_channel_y == 576",
                "args.ncols_dst % 8 == 0",
                "y+low480*36, im_dst",
                "if (tid < 144)",
                "const int part=tid/72, col=tid%72;",
                "const int valid=im480_valid(other,panel,col);",
                "return 288*panel+4*col;",
                "return col < 9*im480_columns(other,panel);",
                "return panel?other:8;",
            )
        ),
        "unverified activation layout",
    )
    if variant is None:
        return source
    need(
        type(variant) is dict and set(variant) == {"unit", "unsigned", "lane"},
        "expected packed index",
    )
    expr = space.Index(**variant).expression()
    changed = g.CHANGE(text, OLD, expr)
    need(g.CHANGE(changed, expr, OLD) == text, "multiple interventions")
    return changed.encode()


def prepare(
    stock, raw, parents, design, score, results, points, protocol, current, earlier
):
    plan = proposal(design, score, results, points, protocol, current, earlier)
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
            action, original, parent = parents[name]
            need(parent == design["entries"]["0"][name], "wrong reader parent")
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
        len({r["full"] for v in entries.values() for r in v.values()} - already) == 56
        and units["0"] == design["units"]["0"],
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
