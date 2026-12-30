"""Build the scale wiring panel in one CUDA translation unit.

Keep the per-entry arithmetic and the original public probe names. Give
the two file-scope helper templates distinct names for each program.
There is no device or activation interface.
"""

import re
import sys

from ironmule._experience_store import sha

from . import dream_scale665_cuda as original
from .dream_match import need

BASE = original.BASE
DENY = {"device": False, "grant": False, "service": False, "eligible": False}
OLD_UNIT = "1b33327ce8057aa2cf46018951ea8adc38d20a372ba4bcb22028969432c93ca2"
arms = original.arms
symbol = original.symbol
parent = original.parent


def helpers(a):
    need(type(a) is original.Variant, "unregistered scale variant")
    for kind, count in (("send", 3), ("fold", 2)):
        yield f"im_{kind}631_7", f"im_{kind}794_{a.key}", count


def _check(text, a):
    for old, new, n in helpers(a):
        need(
            old not in text
            and text.count(new) == n
            and text.count(f"void {new}(") == 1
            and text.count(new + "<") == n - 1,
            "ambiguous local template",
        )


def restore(a, text):
    _check(text, a)
    before = original.basis.operation.modify(text, helpers(a), inverse=True)
    return original.restore(a, before)


def changes(a, before):
    source = original.changes(a, before)
    result = original.basis.operation.modify(source, helpers(a))
    need(restore(a, result) == before, "non-reversible specialization")
    return result


def header(a, base):
    return changes(a, parent(a, base))


def probe(a, base):
    return original.basis.previous.wrapper(a, base, sys.modules[__name__], "665")


def normalize(text):
    """Undo just the local names, rejecting cross-program references."""
    need(type(text) is str, "bad compilation input")
    order = []
    for a in arms():
        _check(text, a)
        (_, send, _), (_, fold, _) = helpers(a)
        entry = symbol(a)
        order.extend((send, fold, send, send, entry, fold, entry))
    need(
        re.findall(r"\bim_(?:(?:send|fold)794|scale665)_\d+\b", text) == order,
        "crossed helper or entry",
    )
    for a in arms():
        for old, new, _ in helpers(a):
            text = text.replace(new, old)
    return text


def check_unit(text):
    need(sha(normalize(text).encode()) == OLD_UNIT, "changed scale computation")


def prepare(base, stock, raw):
    from . import dream_pairs480_build as pipeline

    sources, recipe, info = original.basis.build.prepare(
        base, stock, raw, sys.modules[__name__]
    )
    check_unit(sources[pipeline.INSTANTIATION].decode())
    return sources, recipe, info
