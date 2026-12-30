"""Remove only the proven unused helper in relative-address programs."""

from ironmule._experience_store import encode, sha

from . import dream_address533_cuda as original
from .dream_match import need

PRE = "0f656ca1e31eeb3bcb521e59774df017339a17a8ac418d37b5d24b340cc790fa"
DEFINITION = "IM275_FN int im480_from(int panel, int col) { return 288*panel+4*col; }\n"
HOOK = "IM275_FN int im480_id("


def prune(text):
    need(type(text) is bytes and text.count(b"im480_from") == 1, "live helper")
    raw = text.decode()
    short = original.g.CHANGE(raw, DEFINITION + HOOK, HOOK)
    need(
        original.g.CHANGE(short, HOOK, DEFINITION + HOOK) == raw
        and "im480_from" not in short,
        "unknown helper",
    )
    return short.encode()


def lower(header, a, pin, mask, expr):
    source = original.lower(header, a, pin, mask, expr)
    if mask & 1:
        return prune(source)
    need(source.count(b"im480_from") == 2, "unbound helper")
    return source


def prepare(files, proof, parents):
    need(
        sha(encode(proof)) == PRE and set(files) == set(proof["units"]),
        "changed initial program",
    )
    expr, _ = original.search.synthesize()
    result = {}
    entries = {}
    units = {}
    key = original.g.base.INSTANTIATION
    for group, (data, recipe) in files.items():
        template = proof["entries"][group]
        meta = proof["units"][group]
        entries[group] = {}
        source = data[key].decode()
        need(
            sha(data[key]) == meta["source"] and sha(encode(recipe)) == proof["recipe"],
            "different unit",
        )
        before = source
        changes = []
        for name in meta["arms"]:
            a, baseline, pin = parents[name]
            previous = template[name]
            current = lower(baseline, a, pin, int(group), expr)
            code = original.wrap(current, a).replace(
                "_z495" + a.program.key, "_z533" + a.key
            )
            if int(group) & 1:
                edit = DEFINITION.replace("im480_from", "im480_from_z533" + name)
                target = HOOK.replace("im480_id", "im480_id_z533" + name)
                source = original.g.CHANGE(source, edit + target, target)
                changes.append((edit, target))
            need(source.count(code) == 1, "incorrect lowering")
            entries[group][name] = previous | {
                "full": sha(current),
                "stub": sha(code.encode()),
            }
        restored = source
        for edit, target in reversed(changes):
            restored = original.g.CHANGE(restored, target, edit + target)
        need(
            restored == before and len(changes) == 8 * (int(group) & 1),
            "failed inverse",
        )
        inputs = data | {key: source.encode()}
        units[group] = {
            "source": sha(inputs[key]),
            "files": sha(encode({k: sha(v) for k, v in inputs.items()})),
            "arms": meta["arms"],
        }
        if not int(group) & 1:
            need(
                units[group] == meta and entries[group] == template,
                "changed control or other factor",
            )
        result[group] = inputs, recipe
    return result, proof | {
        "entries": entries,
        "units": units,
        "pruned_from": PRE,
        "control": "address5330",
    }
