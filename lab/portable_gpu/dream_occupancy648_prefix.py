"""Exact framing for a width fault detected after earlier valid CPU samples.

An incomplete response never counts as a numerical control. Require
whole clean bytes up to the first failing predicate and an exact terminal.
"""

from ironmule._experience_store import sha

from .dream_match import need

WIDTHS = {"fold": (2, 1, 3, 4), "single": (8, 8, 5)}
LIMITS = {
    "foldbound2": ("fold", 2),
    "foldbound3": ("fold", 3),
    "singlebound6": ("single", 6),
}
SITES = {"fold": 797, "single": 1028}


def offset(kind, width):
    return 8 * (29 * 8 + 512 + 4 + 16 * SITES[kind]) + 4096 * width


def expected(name):
    need(type(name) is str and name in LIMITS, "unknown width fault")
    key, limit = LIMITS[name]
    cases = WIDTHS[key]
    changed = [i for i, n in enumerate(cases) if (n <= limit) != (n <= 4)]
    need(changed, "vacuous width fault")
    index = changed[0]
    length = sum(offset(key, width) for width in cases[:index])
    terminal = (
        f"rejected wrong-width-route sample={index} cta=0 pc=53 t=-1 line=54\n".encode()
    )
    return index, length, terminal


def verify(name, kind, claim, raw, reference, inputs):
    index, n, terminal = expected(name)
    need(
        type(kind) is str
        and kind == LIMITS[name][0]
        and claim == "wrong-width-route"
        and type(inputs) is tuple
        and all(type(w) is int for w in inputs)
        and inputs == WIDTHS[kind],
        "wrong control",
    )
    need(
        type(raw) is type(reference) is bytes
        and len(reference) == sum(offset(kind, w) for w in inputs)
        and len(raw) == n + len(terminal)
        and raw[:n] == reference[:n]
        and raw[n:] == terminal,
        "truncated, altered or misdirected probe",
    )
    return {
        "observed": claim,
        "confirmed": True,
        "before": index,
        "length": n,
        "prefix": sha(raw[:n]),
        "terminal": sha(terminal),
    }
