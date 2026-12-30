"""Independent address extraction and exact host projection of the emitted J8 loop."""

import re
from pathlib import Path

from ironmule._experience_store import sha

from . import dream_pipeline441 as host
from . import dream_pipeline442_correction as fixture
from . import dream_slots459_build as build
from .dream_match import need

gen = build.gen
reference = host.reference
once = gen.once


def trace(old, updated, arm):
    """Peel only recognized changes, then require byte identity with the original."""
    original = gen.ancestor(arm)
    route = gen.path(arm)
    layout = route.local
    prior = old.decode("ascii")
    text = updated.decode("ascii")
    base, old_body = gen.split(prior)
    p = prior.index(base)
    before = once(
        prior[:p], "    constexpr int span440=" + str(layout.span) + ";\n", ""
    )
    after = prior[p + len(base) :]
    need(
        text.count(gen.name(arm)) == 2 and text.count(gen.MARKER) == 2,
        "ambiguous scope",
    )
    text = text.replace(gen.name(arm), gen.base.name(original)).replace(
        gen.MARKER, gen.base.MARKER
    )
    need(text.startswith(before) and text.endswith(after), "outside loop")
    loop = text[len(before) : -len(after)]
    paired = arm[0] == "p"
    repeat = 2 if paired else 1
    carries = "    unsigned cursor459=0;\n" if not paired else ""
    boundary = (
        carries
        + "#pragma unroll 1\n    for (int index459=kb0_start; index459<kb0_stop; index459+="
        + str(repeat)
        + "*blocks_per_iter) {\n"
    )
    body = loop.removeprefix(boundary)
    need(body != loop, "unexpected loop boundary")
    cursor = 0
    code = ""
    if not paired:
        updates = body.splitlines()[0]
        need(
            updates
            in (
                f"        const unsigned next459=(cursor459 ^ {layout.span}u);",
                f"        const unsigned next459=({layout.span}u - cursor459);",
            ),
            "unknown carry",
        )
        need(("^" in updates) == (arm[0] == "x"), "changed recurrence")
        code = updates.strip()
        body = body[len(updates) + 1 :]
    chunks = []
    for index in range(repeat):
        prefix = "        {\n        const int kb0=index459+" + str(index) + ";"
        need(body.startswith(prefix), "nonconsecutive reduction")
        body = body[len(prefix) :]
        position = re.match(
            r"\n        int \* tile_y = im_stage \+ J \+ ([0-9]+|cursor459);\n", body
        )
        need(position, "cursor not found")
        current = position[1]
        following = "next459"
        if paired:
            need(
                current.isdigit()
                and str(int(current)) == current
                and int(current) < 2 * layout.span,
                "unrecognized literal",
            )
            following = str(layout.span - int(current)) if layout.slots == 2 else "0"
        else:
            need(current == "cursor459", "wrong register")
        need(int(current) % (layout.span) == 0 if paired else True, "unaligned offset")
        check = once(
            old_body,
            "im_stage + J + span440*"
            + ("(kb0 & 1)" if layout.slots == 2 else "0")
            + ";",
            "im_stage + J + " + current + ";",
        )
        if route.prefetched:
            check = once(
                check,
                "im_stage + J + span440*((kb0+1)&1)",
                "im_stage + J + " + following,
            )
        need(
            body.startswith(check + "        }\n"),
            "unexpected change to compute or copy",
        )
        body = body[len(check + "        }\n") :]
        chunks.append((current, following))
    need(
        body == ("" if paired else "        cursor459=next459;\n") + "    }",
        "unexpected update",
    )
    offsets = []
    for k in range(8):
        read, issue = chunks[k % repeat]
        if paired:
            slot = int(read)
            nxt = int(issue)
        else:
            slot = cursor
            nxt = cursor ^ layout.span if "^" in code else layout.span - cursor
        need(
            slot == layout.span * (k % layout.slots)
            and (
                not route.prefetched
                or k == 7
                or nxt == layout.span * ((k + 1) % layout.slots)
            ),
            "wrong buffer identity",
        )
        offsets.append(slot)
        cursor = nxt
    need(cursor == 0, "open orbit")
    if paired:
        material = (
            "return width+((kb0%2)==0 ? " + chunks[0][0] + " : " + chunks[1][0] + ");"
        )
    else:
        material = (
            "unsigned cursor459=0; for(int t=0;t<kb0;++t) { "
            + code
            + " cursor459=next459; } return width+int(cursor459);"
        )
    return material, offsets


def project(old, updated, arm, parent):
    literal, offsets = trace(old, updated, arm)
    stage = host._stage(old.decode("ascii"), gen.ancestor(arm), parent)
    start = stage.index("    static int base(int kb0)")
    end = stage.index("    }\n", start) + 6
    section = "    static int base(int kb0) {\n        " + literal + "\n    }\n"
    result = stage[:start] + section + stage[end:]
    return once(
        result, "struct Trace_" + gen.ancestor(arm) + " {", "struct Trace_" + arm + " {"
    ), offsets


def program(stock, raw):
    previous, generated = build.headers(stock, raw)
    template = Path(host.__file__).with_name("dream_matrix415.cpp").read_bytes()
    body = fixture.material(Path(host.__file__).with_suffix(".cpp"))
    cpp = host._frame(template, body)
    decode = host.earlier.host.old.decode(
        host.earlier.host.gen.planner.CONTROL,
        host.earlier.host.gen.base.planner.plan(raw),
    )
    selectors = []
    evidence = {}
    for arm in gen.ARMS:
        original = gen.ancestor(arm)
        part, offsets = project(previous[original], generated[arm], arm, "lxmh1")
        decode += part
        evidence[arm] = {
            "offsets": offsets,
            "cpp": sha(part.encode("ascii")),
            "compiled_header": sha(generated[arm]),
            "parent": sha(previous[original]),
        }
        selectors.append(
            f'    if(!std::strcmp(argv[1],"{arm}")) dispatch=project441<Trace_{arm}>;'
        )
    return (
        once(cpp, "    // IM441_SELECT", "\n".join(selectors)).encode("ascii"),
        decode.encode("ascii"),
        evidence,
    )
