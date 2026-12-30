"""Commute the global header read and its read-only asynchronous copy group.

The closed transformation has a verified inverse on the exact source bytes.
No change to the phase index, source pointer, predicate, shared memory or
wait. The symbols stay identical across the two isolated compilations.
"""

from ironmule._experience_store import encode, sha

from . import dream_nibble516_cuda as base
from . import dream_nibble520_search as search
from .dream_match import need

g = base.g
MANIFEST = "e8dafe45b4a62be507de186a63c91fd8815e4e0e961238d0dab38f12c08ef84e"
READ = '            asm volatile("ld.global.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(w0), "=r"(w1), "=r"(w2), "=r"(w3) : "l"(from293) : "memory");\n'
ISSUE = (
    "        im440_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,tile_y);\n",
    "        im480_issue(x,x_gate,offset_x,y,ncols_y,tile_y_j_sup,stride_row_x,kb0,base480);\n",
)


def exchange(paired, widened):
    right = ISSUE[int(paired)]
    at = "im480_tid(tid)" if paired else "tid"
    head = g.INIT + "\n" + ("        float2 scale495[4];\n" if widened else "")
    head += "        {\n"
    head += f"            const int r=im418_writer({at}), half_index=tid%2;\n"
    head += """            const auto *p=ggml_cuda_mmq_x_row<block_q4_K,true>(
                x,x_gate,offset_x+kb0,r,stride_row_x);
            unsigned w0, w1, w2, w3;
            const auto *from293=reinterpret_cast<const char *>(p);
"""
    head += READ
    return right + head, head + right


def lift(header, a, manifest):
    p = a.program
    need(
        sha(header) == manifest["full"]
        and manifest["name"] == base.symbol(a)
        and manifest["program"] == [p.paired, p.segmented, p.mask]
        and manifest["correction"] == a.correction,
        "unrecognized predecessor",
    )
    prior = header.decode("utf8")
    n = 2 + 2 * int(p.paired)
    need(
        prior.count(READ) == n and prior.count("cp.async.wait_group 0;") == n,
        "unknown source operations",
    )
    text = prior
    pairs = [
        exchange(kind, bool(p.mask))
        for kind in ((False, True) if p.paired else (False,))
    ]
    for old, new in pairs:
        need(new not in text, "repeated edit")
        text = g.CHANGE(text, old, new, 2)
    restored = text
    for old, new in reversed(pairs):
        restored = g.CHANGE(restored, new, old, 2)
    need(
        restored == prior and len(text) == len(prior) and text != prior,
        "failed inverse",
    )

    def wrap(source):
        normalized = g.CHANGE(source, base.symbol(a), g.symbol(p), 2).encode("utf8")
        compact = g.wrap(normalized, p)
        compact = g.CHANGE(compact, "inspect495_" + p.key, "inspect516_" + a.key)
        return g.CHANGE(compact, g.symbol(p), base.symbol(a), 2)

    need(sha(wrap(restored).encode()) == manifest["stub"], "different original stub")
    return text.encode("utf8"), wrap(text)


def prepare(stock, raw, parents, proof, previous, failures, protocol):
    decision = search.propose(failures, protocol)
    need(
        decision["intervention"] == "load_before_async_group"
        and sha(encode(previous) + b"\n") == MANIFEST
        and tuple(map(sha, parents)) == (g.PARENT, g.PAIRED),
        "different intervention or parents",
    )
    recipe = g.base.compile_steps(raw, False)
    need(sha(encode(recipe)) == previous["recipe"], "different compiler protocol")
    base.oracle.prepare(proof)
    selected = proof["per_nibble"]["high"]["selected"]
    _, route = g.schedule()
    units = {}
    entries = {}
    files = {}
    for i, programs in enumerate(g.channels.panel()):
        for correction in ("x", "y"):
            tag = correction + str(i)
            bodies = []
            arms = []
            for p in programs:
                a = base.Action(p, correction)
                prior = previous["entries"][a.key]
                before, stub = base.lower(parents[int(p.paired)], route, a, selected)
                need(sha(stub.encode()) == prior["stub"], "altered supplier")
                full, part = lift(before, a, prior)
                arms.append(a.key)
                bodies.append(part)
                entries[a.key] = {
                    **prior,
                    "parent": sha(before),
                    "full": sha(full),
                    "stub": sha(part.encode()),
                }
            need(arms == previous["units"][tag]["arms"], "order changed")
            code = g.CHANGE(
                stock[g.base.INSTANTIATION].decode("utf8"),
                "DECL_MMQ_CASE(GGML_TYPE_Q4_K);",
                "\n".join(bodies),
            )
            need(
                code.count("<<<") == len(arms) == 8
                and all(code.count(entries[k]["name"]) == 2 for k in arms),
                "unknown launch",
            )
            content = code.encode()
            sources = stock | {g.base.INSTANTIATION: content}
            units[tag] = {
                "files": sha(encode({k: sha(v) for k, v in sources.items()})),
                "source": sha(content),
                "arms": arms,
            }
            files[tag] = sources, recipe
    need(
        set(entries) == set(previous["entries"])
        and len({r["full"] for r in entries.values()}) == 128,
        "partial coverage",
    )
    return files, {
        "units": units,
        "entries": entries,
        "writer": g.WRITER,
        "protocol": search.PLAN,
        "witness": base.ARITHMETIC,
        "previous": MANIFEST,
        "recipe": sha(encode(recipe)),
        "shared_bytes": 18720,
        "decision": sha(encode(decision)),
        "device": False,
        "grant": False,
    }
