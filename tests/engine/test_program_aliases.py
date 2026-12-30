"""Receipt reuse is an exact equivalence, never a cheaper second vote."""

import pytest

from ironmule import program_aliases as aliases


def test_independent_execution_levels_and_previous_parent_precede_new_aliases():
    header = b"verified receipt"
    root = (aliases.Program("old", b"A", header),)
    names = tuple("abcdefgh")

    def index(data):
        return aliases.representatives(
            tuple(
                aliases.Program(n, x.encode(), header)
                for n, x in zip(names, data, strict=True)
            ),
            controls=root,
        )

    top = index("BMHICJLL")
    bottom = index("BAHICKKL")
    assert bottom["b"] == "old" and bottom["g"] == "f" and top["h"] == "g"
    assert aliases.rectangle((names[:4], names[4:]), top, bottom) == (0,)
    with pytest.raises(ValueError):
        aliases.representatives(
            (aliases.Program("a", b"A", b"other input"),), controls=root
        )
    with pytest.raises(ValueError):
        aliases.representatives(root, controls=root)
    for invalid in (
        {**top, "a": "b"},
        {**top, "a": "missing"},
        {**top, "g": "f"},
        {k: v for k, v in bottom.items() if k != "h"},
    ):
        with pytest.raises(ValueError):
            aliases.rectangle((names[:4], names[4:]), invalid)


def test_matching_digest_is_not_a_substitute_for_equal_content(monkeypatch):
    monkeypatch.setattr(aliases, "sha", lambda _: "same")
    with pytest.raises(ValueError):
        aliases.representatives(
            (
                aliases.Program("a", b"original", b"fixture"),
                aliases.Program("b", b"changed", b"fixture"),
            )
        )
