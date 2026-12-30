"""A diagnostic lane for programs rejected at the strict overlap gate.

An issued group and a committed group are different events. Never
feed the diagnostics back as the original seven early commits.
"""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_slots464_checks as strict
from . import dream_slots465_operands as order
from .dream_match import need

repair, study, tr, proof = strict.repair, strict.study, strict.tr, strict.proof
same = study.same
BLOCKED = ("pj8p3", "pj8p4", "pj8x3", "pj8x4")
SIGNATURE = [0, 1, 0, 1, 0, 1, 0, 0]
PINS = {
    "veto464.md": "883737b2a8820d73d4a2bc93da99885410139e6e381a1ea9f16e0b914da404c5",
    "resume464.py": "0716d590005f86858a31f4782ea207b788e54e30f9c9cc621e8417e52f3f2f8d",
    "preserve464b.py": "a4a85a026af3b6bfc126bef977e907b099a2792dbe31d6d7bf860b4485ab5298",
    "halt464b.json": "0843d921124ac487ca9f6ac0f183b466be206406a478ee3a046e4d8bca651fd0",
}


def sources():
    """Only for negative diagnostics. Reject every regular layout."""
    once = tr.body.once
    prior = repair.sources()
    main = prior["main.cpp"].decode("ascii")
    header = prior["ptx.hpp"].decode("ascii")
    main = once(
        main,
        "    const auto &m=layout;",
        r"""    const auto &m=layout;
    check(m.abi==2 && (m.phase==3 || m.phase==4) && m.slots==2,
          "diagnostic-only");""",
    )
    main = once(
        main, "leads==(layout.phase>=3 ? 7 : 0)", "leads==3 && missing==4 && gaps==0x55"
    )
    header = once(header, "leads=0,header=0", "leads=0,missing=0,gaps=0,header=0")
    header = once(
        header,
        'check(ahead==(layout.phase>=3 && k<7),"overlap-order");',
        r"""check(k>=0 && k<8 && waits==k+1,"observed-stage");
            if(k%2==0) {
                check(!ahead && commits==waits && copies==1168,"missing-commit");
                for(int lane=0;lane<threads;++lane)
                    check(masks[lane]==(lane<144 ? 31 : 15),"group-not-issued");
                ++missing;
                gaps|=1<<k;
            } else {
                check(ahead==(k<7) && !copies && commits==waits+int(ahead),"overlap-order");
            }""",
    )
    return {"main.cpp": main.encode("ascii"), "ptx.hpp": header.encode("ascii")}


def profile(raw, p, arm):
    """Expand actual control flow. Exclude @!PT LDS no-ops from first use."""
    image = study.get(raw, "asm-" + arm)["image"]
    text = proof.text(raw["sass-" + arm + ".z"], 512 << 10)
    body = proof.listing.parse(text, image, arm)
    path = tr.gen.path(arm)
    v = order.Sequence(body, p, path, tr.period(arm))
    events = []
    for i, wait in enumerate(v.waits):
        end = v.waits[i + 1] if i < 7 else v.last
        group = [j for j in range(wait, end) if v.stream[j] in ("Copy", "Fill")]
        loads = [
            j
            for j in range(wait, end)
            if v.stream[j] in ("Matrix", "Scalar", "Shared4") and v.code[j][0] != "@!PT"
        ]
        later = v.commits[i + 1] if i < 7 else None
        before = [j for j in loads if later is not None and j < later]
        need(
            loads
            and all(not v.code[j][0] for j in loads)
            and len(group) == 5 * int(i < 7)
            and all(j < later < end for j in group),
            "unknown prefetch relationship",
        )
        events.append(
            {
                "first": v.static[loads[0]],
                "commit": v.static[later] if i < 7 else None,
                "issued": int(i < 7 and group[-1] < loads[0]),
                "early": int(i < 7 and not before),
                "crossed": [v.static[j] for j in before] if path.prefetched else [],
            }
        )
    issued = [x["issued"] for x in events]
    early = [x["early"] for x in events]
    target = [int(path.prefetched)] * 7 + [0]
    same(issued, target)
    denied = early != target
    need(denied == (arm in BLOCKED), "unregistered rejection")
    same(early, SIGNATURE if denied else target)
    same([len(x["crossed"]) for x in events], [7, 0] * 4 if denied else [0] * 8)
    return {
        "events": events,
        "issued": sum(issued),
        "committed": sum(early),
        "missing": sum(issued) - sum(early),
        "rejected": denied,
    }


def plan(raw, programs, resume):
    for k, v in PINS.items():
        need(sha(raw[k]) == v, "changed failure history")
    halt = study.get(raw, "halt464b")
    files = halt["files"]
    failed = halt["stop"]
    need(
        repair.receipt(resume) == files["freeze.json"]
        and repair.receipt(failed) == files["use-arithpj8x4.json"]
        and halt["observed"] == 2
        and halt["success"] is False
        and sha(halt["monitor"].encode()) == files["arithpj8x4.monitor"]
        and sha(halt["stderr"].encode()) == files["arithpj8x4.stderr"]
        and halt["stderr"]
        == "rejected overlap-order sample=0 cta=0 pc=268 t=-1 line=269\n"
        and halt["monitor"].endswith('{ "exit-code": 93 }\n')
        and proof.index(failed["start"]),
        "missing adverse marker",
    )
    same(
        resume["design"]["order"][:4],
        ["arithpj8p0", "arithxj8p2", "arithsj8x4", "arithpj8x4"],
    )
    same(
        failed,
        {
            "arm": "pj8x4",
            "index": 0,
            "code": sha(programs["pj8x4"].code),
            "freeze": sha(encode(resume)),
            "binary": failed["binary"],
            "start": failed["start"],
            "tag": "arithpj8x4",
            "mode": "marker",
        },
    )
    profiles = {k: profile(raw, p, k) for k, p in programs.items()}
    same([k for k, x in profiles.items() if x["rejected"]], list(BLOCKED))
    sample = profiles["pj8x4"]["events"][0]
    need(
        sample["first"] == 268 and sample["commit"] == 276, "unexplained fourth marker"
    )
    return {
        "original": PINS,
        "blocked": list(BLOCKED),
        "prior": failed["freeze"],
        "halted": failed["start"],
        "launch": sha(raw["diagnostic464.py"]),
        "files": {
            m.__name__: sha(Path(m.__file__).read_bytes())
            for m in (strict, repair, order)
        },
        "reader": sha(Path(__file__).read_bytes()),
        "verification": sha(
            Path(__file__).with_name("dream_slots464_observed.py").read_bytes()
        ),
        "source": {k: sha(v) for k, v in sources().items()},
        "order": profiles,
        "suffix": resume["design"]["order"][3:],
        "vectors": resume["design"]["spec"]["markers"],
        "eligible": False,
    }


def check(raw, docs, ledger, last, programs):
    diag = docs["diagnostic"]
    meta = diag["freeze"]
    resume = docs["resume"]
    halt = study.get(raw, "halt464b")
    files = halt["files"]
    stop = halt["stop"]
    now = meta["t"]
    need(
        proof.index(now)
        and last < stop["start"] < now
        and stop["binary"] == resume["built"]["binary"]
        and all(
            repair.receipt(j) == files["view-" + j["tag"] + ".json"]
            for j in docs["steps"][1:3]
        )
        and repair.receipt(resume["built"]) == files["built.json"]
        and all(
            repair.receipt(j) == files["compile" + str(i) + ".json"]
            for i, j in enumerate(resume["compile"])
        ),
        "unaccounted interruption",
    )
    same(meta, {"t": now, "study": plan(raw, programs, resume["freeze"])})
    build = diag["built"]
    steps = diag["compile"]
    args = study.get(raw, "begin419b")["args"]
    need(
        len(args) == len(steps) == 3
        and study.body_limits(proof.prior.prior._bound(raw["assembly464c.z"]))
        == build["asm"]
        and proof.digest(build["object"])
        and proof.digest(build["binary"])
        and all(
            build[k] not in {docs["built"][k], resume["built"][k]}
            for k in ("object", "binary", "asm")
        )
        and build["source"] == sha(encode(meta)),
        "wrong diagnostic reader",
    )
    for i, (job, argv) in enumerate(zip(steps, args, strict=True)):
        elapsed = ledger.accept(job["worker"], "checkc464cc" + str(i), argv)
        now = study.interval(job, now, elapsed)
    need(proof.index(build["end"]) and build["end"] > now, "uncommitted diagnostics")
    return build["end"]
