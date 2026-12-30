"""Bind the existing isolated CPU verifier to the mixed schedule."""

from ironmule._experience_store import sha

from . import dream_lanes499_host as prior
from .dream_match import need

BASE = "319c301914c028ea6161969d8b8f204a790d0125298aceef5a5eedd39df35bef"


def sources():
    stock = prior.sources()
    need(
        sha(stock["main.cpp"]) == BASE
        and sha(stock["ptx.hpp"]) == prior.BASE["ptx.hpp"],
        "reader drift",
    )
    raw = stock["main.cpp"].decode("ascii")
    for before, after in (
        ('"IM99"', '"IL05"'),
        (
            "z.a[0]<123 && z.a[1]<123",
            "z.a[0]<(used_page?122:121) && z.a[1]<(used_page?122:121)",
        ),
        ("shuffle_count==224", "shuffle_count==(used_page==2?224:192)"),
        (
            "header_after_wait+=U(waits==header+1);",
            'check(waits==header,"late-header");',
        ),
    ):
        raw = prior.origin.change(raw, before, after)
    return stock | {"main.cpp": raw.encode("ascii")}
