"""One bounded quality gate before spending an HTTP diagnostic claim."""

from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_wave as wave

need, trace, DENY, ROOT = wave.need, wave.trace, wave.DENY, wave.ROOT
ANCHOR = "59f54d24810a41a9207bcdc151f57bf4984175da42bd0ca185401c95f0d4875e"
CELLS = tuple(product((26, 55), (1, 5)))
FAMILIES = ("repeat", "question", "lookup")
LIMIT = 12


def task(family, example, width, digits):
    need(
        family in FAMILIES
        and (width, digits) in CELLS
        and type(example) is int
        and 1 <= example <= 9,
        "probe domain",
    )
    target = str(example if digits == 1 else 60000 + example * 113 + width)
    i = (example - 1) % 3
    label = "ABC"[i]
    if width == 55:
        values = [
            str((1000000 if digits == 1 else 20000) + example * 971 + j * 49)
            for j in range(3)
        ]
        values[i] = target
        context = ", ".join(
            f"{letter} = {v}" for letter, v in zip("ABC", values, strict=True)
        )
        prompt = f"Given the records {context}, what is the value for {label}? Reply with the answer only."
    elif family == "repeat":
        intro = "Repeat the following single digit" if digits == 1 else "Repeat"
        prompt = f"{intro} {target}. Reply with the number only."
    elif family == "question":
        intro = "What is the following number:" if digits == 1 else "What is"
        prompt = f"{intro} {target}? Reply with digits only."
    else:
        suffix = " Use digits only." if digits == 1 else ""
        prompt = f"If {label} = {target}, what is {label}?{suffix}"
    return trace.prompts.Task(f"{example}.{width}.{digits}", prompt, target, LIMIT)


def panel(family, examples):
    return [task(family, i, w, d) for i in examples for w, d in CELLS]


def identity(tasks):
    return sha(encode([[x.key, x.prompt, x.expected, x.limit] for x in tasks]))


def design(db):
    row = wave.record(db, "decision")
    need(
        row
        and sha(encode(row["payload"])) == ANCHOR
        and row["payload"]["quality_preflight_required"]
        and row["payload"]["next_diagnostic"]
        == "trace_first_wave_request_identity_and_ready_time",
        "wave decision",
    )
    candidates = {}
    for f in FAMILIES:
        groups = [panel(f, r) for r in ((1, 2), (3, 4), (5, 6, 7, 8), (9,))]
        prompts = [t.prompt for g in groups for t in g]
        need(len(prompts) == len(set(prompts)) == 36, "prompt leakage")
        candidates[f] = [identity(g) for g in groups]
    return row["id"], {
        "decision": ANCHOR,
        "candidates": candidates,
        "order": list(FAMILIES),
        "max_attempts": len(FAMILIES),
        "stop": "first_complete_or_exhausted",
        "holdout": "never_select",
        "max_tokens": LIMIT,
        "repeat": False,
        "training_allowed": False,
        **DENY,
    }


def render(tok, t):
    ids = trace.render(tok, t)
    need(len(ids) == int(t.key.split(".")[1]), "prompt width")
    return ids


def quality(tok, t, tokens, reason):
    expected = tok.encode(t.expected)
    stop = set(tok.eos_token_ids)
    need(
        len(expected) == len(t.expected)
        and 1 <= len(tokens) <= t.limit
        and all(type(x) is int and 0 <= x < tok.n_vocab for x in tokens)
        and not stop.intersection(tokens[:-1]),
        "tokens",
    )
    ended = tokens[-1] in stop
    need(
        reason == ("eos" if ended else "length") and (ended or len(tokens) == t.limit),
        "stop count",
    )
    if not ended:
        return "truncated"
    if tok.decode(tokens[:-1]) != t.expected:
        return "text"
    return "correct" if tokens[:-1] == expected else "tokenization"


def choose(tok, request):
    # All families share the same 55-token controls. Spend them only once.
    cache = {}
    attempts = []
    chosen = None
    for family in FAMILIES:
        for index, examples in enumerate(((1, 2), (3, 4))):
            reasons = []
            for t in panel(family, examples):
                key = sha(encode(render(tok, t)))
                if key not in cache:
                    tokens, reason = request(t, key)
                    cache[key] = quality(tok, t, tokens, reason)
                reasons.append(cache[key])
            attempts.append({"family": family, "stage": index, "checks": reasons})
            if set(reasons) != {"correct"}:
                break
        else:
            chosen = family
            break
        if any(reasons[i] != "correct" for i in (2, 3, 6, 7)):
            break
    return {
        "selected": chosen,
        "attempts": attempts,
        "answers": len(cache),
        "correct": sum(x == "correct" for x in cache.values()),
        "repeat": False,
        **DENY,
    }


def record(db, kind):
    rows = list(db.entries(kind="ready." + kind))
    need(
        len(rows) <= 1 and all(not row["imported"] for row in rows),
        "local ready history",
    )
    return rows[0] if rows else None


def scope(*names):
    return {
        f: sha((ROOT / f).read_bytes())
        for f in ("dream_ready.py", *("dream_ready_" + x + ".py" for x in names))
    }
