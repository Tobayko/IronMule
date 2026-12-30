"""Restrict the bounded unsigned-A CPU evaluator to the selected paired image."""

from . import dream_nibble527_host as parent
from .dream_match import need


def sources():
    stock = parent.wide()
    raw = stock["main.cpp"].decode("ascii")
    for before, after in (
        ('"IL05"', '"IA44"'),
        ("m.phase<=2", "(m.phase==1 || m.phase==2)"),
        (
            "m.count==(m.phase==2 ? 1068u : m.phase==1 ? 1087u : 1056u)",
            "m.count==(m.phase==2?1037u:1070u)",
        ),
        (
            "z.a[0]<(used_page?122:121) && z.a[1]<(used_page?122:121)",
            "z.a[0]<120 && z.a[1]<120",
        ),
        ("shuffle_count==(used_page==2?224:192)", "shuffle_count==192"),
        (
            "z.imm<=1 && z.a[1]<252 && !(z.a[1]%4) && z.a[2]<254",
            "z.imm<=1 && z.a[0]<=116 && z.a[1]<=116 && !(z.a[1]%4) && z.a[2]<=118",
        ),
    ):
        raw = parent.change(raw, before, after)
    need(
        "IA44" in raw
        and "IL05" not in raw
        and 'check(waits==header,"late-header");' in raw,
        "incomplete host",
    )
    return stock | {"main.cpp": raw.encode("ascii")}
