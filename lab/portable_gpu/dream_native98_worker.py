"""Instrument the paired prefill without changing admission, prompt order or polling."""

from types import SimpleNamespace
from unittest.mock import patch

from ironmule._experience_store import encode, sha

from . import dream_fork_worker as prior
from . import dream_native98_numeric as numeric

pair, plan, need = numeric.pair, numeric.plan, numeric.need
play, audit = prior.play, prior.audit


def mode_for(arm, n):
    need(arm in tuple("ABCLSX"), "unknown arm")
    if n not in (52, 110) or arm in "AX":
        return "A"
    if arm in "BC":
        return arm
    return "C" if n == (110 if arm == "L" else 52) else "A"


def admission(panel, lead):
    with patch.object(prior, "plan", plan):
        return {**prior.admission(panel, lead), "panel": panel, "lead": lead}


def fixture():
    return patch.object(
        play,
        "setup",
        SimpleNamespace(tasks=plan.tasks, cross=plan.base.cross, ref=plan.base.ref),
    )


def measure(bridge, tok, panel, lead, arm):
    engine = bridge._engine
    original, trace = engine._decode_batch, play.base.Trace
    observed = []
    events = []

    def start(*args, **kw):
        need(not observed, "duplicate worker clock")
        observed.append(trace(*args, **kw))
        return observed[0]

    def call(batch, outputs, **options):
        need(options.get("notify") is None, "notification path")
        now = observed[0].now
        rows = pair.read(batch)
        need(
            list(outputs) == [i for i, r in enumerate(rows) if r[3]],
            "unexpected native outputs",
        )
        mode = mode_for(arm, len(rows))
        if mode == "A":
            digest = sha(encode(rows))
            begin = now()
            picks = original(batch, outputs, **options)
            evidence = [[[digest, len(rows), begin, now(), picks]], None, []]
        else:
            picks, evidence = pair.run(engine, original, b, rows, mode, now)
        events.append([mode, evidence])
        return picks

    source = admission(panel, lead)
    with (
        pair.scratch(engine) as b,
        fixture(),
        patch.object(play.base, "Trace", start),
        patch.object(engine, "_decode_batch", call),
    ):
        wave = play.wave(bridge, tok, source, "F")
    need(engine._decode_batch == original, "leaked treatment")
    return {"panel": panel, "lead": lead, "arm": arm, "events": events, "wave": wave}


def verify_event(event, mode, call, rows):
    actual, (raw, copy, positions) = event
    _, begin, finish, digest, _members, picks = call
    need(actual == mode, "wrong native treatment")
    if mode == "A":
        need(copy is None and positions == [], "unexpected state change")
        expected = [(digest, len(rows), picks)]
    else:
        k, src, dst = pair.layout(rows)
        n = len(rows) // 2
        expected = [
            (sha(encode(part)), len(part), picks if i else [])
            for i, part in enumerate(pair.parts(rows, mode))
        ]
        need(
            encode(positions)
            == encode(
                [
                    [-1, -1],
                    [k - 1, -1 if mode == "C" else k - 1],
                    [k - 1] * 2,
                    [n - 1] * 2,
                ]
            ),
            "wrong state progression",
        )
        if mode == "C":
            need(
                type(copy) is list
                and len(copy) == 6
                and encode(copy[:4]) == encode([src, dst, 0, -1])
                and all(type(t) is int for t in copy[4:])
                and raw[0][3] < copy[4] < copy[5] < raw[1][2],
                "invalid state copy",
            )
        else:
            need(copy is None, "copy leaked into ablation")
    for step, exp in zip(raw, expected, strict=True):
        h, n, a, b, p = step
        need(
            encode([h, n, p]) == encode(list(exp))
            and type(a) is int
            and type(b) is int
            and begin < a < b <= finish,
            "native rows, picks or clock drift",
        )
        begin = b


def verify(r, spec, serial, ref):
    panel, lead, arm = spec
    w = r["wave"]
    origin = admission(panel, lead)
    jobs = plan.tasks(panel)
    ids = {j.key: serial["ids"][j.key] for j in jobs}
    need(
        set(r) == {"panel", "lead", "arm", "wave", "events"}
        and encode([r[k] for k in ("panel", "lead", "arm")]) == encode(list(spec))
        and w["elapsed"] <= plan.prior.prior.CAP
        and all(
            encode(w[k]) == encode(v)
            for k, v in origin.items()
            if k not in ("panel", "lead")
        )
        and all(
            encode(w["jobs"][k]["tokens"]) == encode(serial["reference"][k][2])
            for k in ids
        ),
        "changed worker output or identity",
    )
    source = {**ref, **origin, "clients": {j.key: {"answer": j.expected} for j in jobs}}
    with fixture():
        metrics = audit.metrics(w, source, ids, "F")
    first = audit.stream.route(w, ids)
    steps = dict.fromkeys(ids, 0)
    pairs = []
    for i, (event, call) in enumerate(zip(r["events"], w["calls"], strict=True)):
        members = call[4]
        rows = []
        for key in members:
            j = steps[key]
            slot = w["jobs"][key]["slot"]
            if j:
                rows.append(
                    [
                        serial["reference"][key][2][j - 1],
                        len(ids[key]) + j - 1,
                        slot,
                        True,
                    ]
                )
            else:
                rows.extend(
                    [
                        [t, u, slot, u + 1 == len(ids[key])]
                        for u, t in enumerate(ids[key])
                    ]
                )
            steps[key] += 1
        if len(rows) in (52, 110):
            need(
                len(members) == 2 and all(first[k] == i for k in members),
                "not a cold pair",
            )
            pair.layout(rows)
            pairs.append(len(rows))
        verify_event(event, mode_for(arm, len(rows)), call, rows)
    need(
        metrics["tokens"] == 47 and sorted(pairs) == [52] * 5 + [110] * 2,
        "changed pair counts",
    )
    return metrics
