"""Lift packet broadcasts above the branch on live expert columns.

The unaltered two input lanes of control are the V606 inline-only
translations. Count all issued broadcasts, even unconsumed values in
warps for which no column exists.
"""

import re
from dataclasses import dataclass

from ironmule._experience_store import encode, sha

from . import dream_narrow606_exchange as exchange
from .dream_match import need

cu = exchange.cu
WAIT = '        asm volatile("cp.async.wait_group 0;" ::: "memory");\n        __syncthreads();\n'
DONE = "        __syncthreads();\n    }\n    if (column<live) {"
LIVE = "        if (column<live) {"
STEP = re.compile(r" +const (?:unsigned|uint4) (ds|c|d)=([^;]+);")
FINAL = re.compile(
    r" +sum([01])=update599_([15])<([0-7])>\(h([01]),a([01]),b([01]),c,d,ds,sum([01])\);"
)


@dataclass(frozen=True)
class Window:
    index: int

    def __post_init__(self):
        need(
            type(self.index) is int and self.index in range(8),
            "unknown exchange window",
        )

    @property
    def key(self):
        return str(self.index)

    @property
    def parent(self):
        return exchange.Repair((self.index & 4) + 1)

    @property
    def early(self):
        return bool(self.index & 1)

    @property
    def extent(self):
        return 8 if self.index & 2 else 2

    def record(self):
        return {
            "source": self.parent.key,
            "window": self.extent,
            "before_wait": self.early,
        }


def arms():
    return tuple(Window(i) for i in range(8))


def select(prior):
    need(
        set(prior) == set("01234567")
        and all(
            not (q["service"] or q["eligible"])
            and "outlined" in q["resource_vetoes"]
            and any(
                k in ("shflsync_idx", "shflsync_idx_p") and n == 72
                for k, n in q["children"]
            )
            for q in prior.values()
        ),
        "missing failed exchanges",
    )
    for j in (0, 4):
        need(
            prior[str(j + 2)]["code"] == prior[str(j + 3)]["code"]
            and prior[str(j + 1)]["children"] == [["shflsync_idx", 72]],
            "changed controls",
        )
    return {
        "selected": ["1", "5"],
        "conditions": {p.key: p.record() for p in arms()},
        "order": list("01452367"),
        "parent": sha(encode(prior)),
        "service": False,
        "eligible": False,
    }


def fragment(a):
    parent = exchange.lower(a.parent)
    need(
        parent.count(WAIT) == parent.count(DONE) == 1
        and parent.index(WAIT) < parent.index(DONE),
        "foreign synchronization",
    )
    return parent[parent.index(WAIT) : parent.index(DONE)]


def _lift(a):
    p = a.parent.parent
    raw = fragment(a)
    decl = []
    pairs = [[] for _ in range(4)]
    steps = [[] for _ in range(8)]
    head = []
    group = 0
    pair = 0
    for line in raw.splitlines():
        if line.startswith("    const uint4 h"):
            decl.append(line.strip())
        elif line.startswith("        const uint4 "):
            pair = group // 2
            pairs[pair].append(line.strip())
        elif step := STEP.fullmatch(line):
            v = step[1]
            head.append(line.strip().replace(f" {v}=", f" {v}{group}="))
        elif final := FINAL.fullmatch(line):
            i, who, g, h, x, y, z = final.groups()
            need(
                who == p.key
                and i == h == x == y == z
                and int(g) == group
                and pair == group // 2,
                "unexpected sum",
            )
            steps[group].append(
                line.strip().replace(",c,d,ds,", f",c{group},d{group},ds{group},")
            )
            group += int(int(i) == p.planes - 1)
        else:
            need(
                line.strip()
                in (
                    "{",
                    "}",
                    "__syncthreads();",
                    LIVE.strip(),
                    WAIT.splitlines()[0].strip(),
                ),
                "unexpected stage",
            )
    need(
        group == 8
        and len(decl) == p.planes
        and len(head) == 24
        and all(len(q) == 2 * p.planes for q in pairs)
        and all(len(q) == p.planes for q in steps),
        "incomplete computation",
    )
    first = []
    rest = []
    for j in range(0, 8, a.extent):
        target = first if not j and a.early else rest
        target.extend("        " + line for line in head[3 * j : 3 * (j + a.extent)])
        rest.append(LIVE)
        if not j:
            rest.extend(
                "            " + line.replace("const uint4 ", "") for line in decl
            )
        for k in range(j // 2, (j + a.extent) // 2):
            rest.append("            {")
            rest.extend(
                "                " + line
                for line in pairs[k] + steps[2 * k] + steps[2 * k + 1]
            )
            rest.append("            }")
        rest.append("        }")
    initial = [f"        uint4 h{i}=make_uint4(0u,0u,0u,0u);" for i in range(p.planes)]
    return "\n".join([*first, WAIT.rstrip(), *initial, *rest]) + "\n"


def audit(a, code):
    """Independent expansion by block offsets, without the transformation."""
    p = a.parent.parent
    tag = "599_" + p.key
    todo = []
    for g in range(8):
        if g == 0 and not a.early:
            todo.extend(WAIT.rstrip().splitlines())
            todo.extend(
                f"        uint4 h{i}=make_uint4(0u,0u,0u,0u);" for i in range(p.planes)
            )
        first = 2 * g + g // 4 + 1
        todo.extend(
            [
                f"        const unsigned ds{g}=lane{tag}<{9 * (g // 4)}>(source.{'xyzw'[g % 4]});",
                f"        const uint4 c{g}=broadcast{tag}<{first}>(source);",
                f"        const uint4 d{g}=broadcast{tag}<{first + 1}>(source);",
            ]
        )
        if (g + 1) % a.extent:
            continue
        if a.early and g + 1 == a.extent:
            todo.extend(WAIT.rstrip().splitlines())
            todo.extend(
                f"        uint4 h{i}=make_uint4(0u,0u,0u,0u);" for i in range(p.planes)
            )
        todo.append(LIVE)
        if g + 1 == a.extent:
            todo.extend(
                f"            h{i}=pull{tag}(slab,head{tag}(r{i}));"
                for i in range(p.planes)
            )
        for b in range(g + 1 - a.extent, g + 1, 2):
            todo.append("            {")
            for i in range(p.planes):
                todo.extend(
                    f"                const uint4 {v}{i}=pull{tag}(slab,pos{tag}(r{i},{b + n}));"
                    for n, v in enumerate("ab")
                )
            for k in (b, b + 1):
                todo.extend(
                    f"                sum{i}=update{tag}<{k}>(h{i},a{i},b{i},c{k},d{k},ds{k},sum{i});"
                    for i in range(p.planes)
                )
            todo.append("            }")
        todo.append("        }")
    need(
        code == "\n".join(todo) + "\n"
        and code.count(WAIT) == 1
        and code.index(WAIT) < code.index("=pull")
        and code.count(LIVE) == 8 // a.extent,
        "misplaced column or branch",
    )
    prior = exchange.identity(a.parent)
    return {
        "inherited": prior,
        "per_warp": 72,
        "eligible_warps": prior["active"],
        "issued_if_one_per_exchange": 8 * 8 * 8 * 72,
        "early_exchanges": 9 * a.extent if a.early else 0,
        "activation_registers": 9 * a.extent,
        "qualified": False,
    }


def lower(a):
    code = _lift(a)
    audit(a, code)
    old = exchange.lower(a.parent)
    return old.replace(fragment(a), code)


def restore(a, body):
    first = exchange.lower(a.parent)
    m = fragment(a)
    left, right = first.split(m)
    need(
        body.startswith(left)
        and body.endswith(right)
        and len(body) > len(left) + len(right),
        "different lowered body",
    )
    audit(a, body[len(left) : -len(right)])
    return sha(first.encode())


def identity(a):
    return audit(a, _lift(a))


def source(a, base, *, probe=False):
    p = a.parent.parent
    original = cu.probe(base, p) if probe else cu.header(base, p).decode()
    before = cu.functions(p)
    after = lower(a)
    restore(a, after)
    need(
        original.count(before) == 1 and ("_z599" + p.key in original) == probe,
        "foreign kernel",
    )
    code = original.replace(before, after)
    # Isolate all generated symbols while preserving the launch signature.
    mapping = [("599_" + p.key, "608_" + a.key)]
    if probe:
        mapping.append(("_z599" + p.key, "_z608" + a.key))
    for src, dst in mapping:
        need(code.count(src) > 0 and dst not in code, "conflicting device names")
        code = code.replace(src, dst)
    check = code
    for src, dst in reversed(mapping):
        check = check.replace(dst, src)
    need(check.replace(after, before) == original, "extra device intervention")
    return code


def symbol(a):
    return "im_sparse608_" + a.key


def prepare(base, stock, raw):
    from . import dream_pairs480_build as pipeline
    from . import dream_pairs483_screen as old

    key = pipeline.INSTANTIATION
    need(sha(stock[key]) == old.UNIT, "foreign instantiation")
    entries = {}
    parts = []
    for a in arms():
        part = source(a, base, probe=True)
        hdr = source(a, base)
        body = lower(a)
        need(part.count(symbol(a)) == hdr.count(symbol(a)) == 2, "bad entry point")
        entries[a.key] = a.record() | {
            "name": symbol(a),
            "parent_body": restore(a, body),
            "integer": sha(cu.lower.core(a.parent.parent).encode()),
            "request": identity(a),
            "header": sha(hdr.encode()),
            "body": sha(body.encode()),
            "sample": sha(part.encode()),
        }
        parts.append(part)
    token = "DECL_MMQ_CASE(GGML_TYPE_Q4_K);"
    need(stock[key].count(token.encode()) == 1, "wrong instantiation")
    body = stock[key].decode().replace(token, "\n".join(parts))
    need(
        body.count("<<<") == 8
        and all(body.count(symbol(a)) == 2 for a in arms())
        and len({x["body"] for x in entries.values()}) == 8,
        "overlapping exchange kernels",
    )
    files = stock | {key: body.encode()}
    return (
        files,
        pipeline.compile_steps(raw, False),
        {
            "files": sha(encode({k: sha(v) for k, v in files.items()})),
            "arms": list(entries),
            "source": sha(files[key]),
            "entries": entries,
        },
    )
