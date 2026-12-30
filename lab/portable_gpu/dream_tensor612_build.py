"""Assemble a finite probe-only panel of tensor interventions on verified parents."""

from ironmule._experience_store import encode, sha

from . import dream_tensor610_cuda as tensor
from .dream_match import need


def prepare(base, stock, raw, maker):
    from . import dream_pairs480_build as pipeline
    from . import dream_pairs483_screen as old

    key = pipeline.INSTANTIATION
    need(sha(stock[key]) == old.UNIT, "different baseline")
    recipes = pipeline.compile_steps(raw, False)
    parts = []
    entries = {}
    for a in maker.arms():
        before = maker.parent(a, base)
        fresh = maker.changes(a, before)
        need(
            type(fresh) is str
            and before != fresh
            and maker.restore(a, fresh) == before,
            "unaccounted source changes",
        )
        name = maker.symbol(a)
        text = maker.header(a, base)
        need(
            text.count(name) == 2
            and text.count("<<<block_nums_xy_tiling, block_dims, 18720, stream>>>")
            == 1,
            "bad tensor dispatch",
        )
        member = maker.probe(a, base)
        need(
            member.count(name) == 2
            and member.count("<<<grid,block,18720,stream>>>") == 1,
            "wrong probe",
        )
        parts.append(member)
        entries[a.key] = {
            "name": name,
            "program": a.wire(),
            "parent": sha(before.encode()),
            "body": sha(fresh.encode()),
            "header": sha(text.encode()),
            "sample": sha(member.encode()),
        }
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    unit = tensor.replace(stock[key].decode(), token, "\n".join(parts))
    need(
        unit.count("<<<") == 8
        and len({v["header"] for v in entries.values()}) == 8
        and all(unit.count(maker.symbol(p)) == 2 for p in maker.arms()),
        "missing entries",
    )
    sources = stock | {key: unit.encode()}
    return (
        sources,
        recipes,
        {
            "files": sha(encode({k: sha(v) for k, v in sources.items()})),
            "arms": list(entries),
            "source": sha(sources[key]),
            "entries": entries,
        },
    )
