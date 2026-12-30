"""Resolve duplicate private template names in trusted generated CUDA probes.

This operates on a small grammar of generated definitions, never arbitrary C++.
Only names in all fragments, with one definition and the same directly visible
uses per fragment, can be localized. Diagnostics cannot supply replacements.
A downstream verifier authenticates both input bytes and the complete rewrite.
"""

import re
from collections import Counter
from dataclasses import dataclass

_PRIVATE = re.compile(
    r"^(?:IM[0-9]+_FN|static __device__ __forceinline__) "
    r"(?:void|bool|int|unsigned) (?P<name>im[a-zA-Z0-9_]+)\(",
    re.MULTILINE,
)
_SUFFIX = re.compile(r"_z[0-9]{4}")


def _require(ok, message):
    if not ok:
        raise ValueError(message)


@dataclass(frozen=True, slots=True)
class Local:
    name: str
    definitions: tuple[int, ...]
    uses: tuple[str, ...]


@dataclass(frozen=True, slots=True)
class Layout:
    sources: tuple[str, ...]
    suffixes: tuple[str, ...]
    bindings: tuple[Local, ...]

    def render(self, slot: int) -> str:
        _require(
            type(slot) is int and 0 <= slot < len(self.sources), "invalid program slot"
        )
        result = self.sources[slot]
        suffix = self.suffixes[slot]
        for local in self.bindings:
            result = result.replace(local.name, local.name + suffix)
        if self.reverse(result, slot) != self.sources[slot]:
            raise ValueError("unaccounted code change")
        return result

    def reverse(self, source: str, slot: int) -> str:
        _require(
            type(slot) is int and 0 <= slot < len(self.sources) and type(source) is str,
            "wrong source slot",
        )
        suffix = self.suffixes[slot]
        result = source
        for local in self.bindings:
            key = local.name + suffix
            _require(result.count(key) == len(local.uses) + 1, "unbound private use")
            result = result.replace(key, local.name)
        _require(result == self.sources[slot], "unexplained code outside private names")
        return result


def _check(source, match, name):
    token = re.escape(name)
    declaration = source.count("\n", 0, match.start()) + 1
    lines = source.split("\n")
    _require(
        declaration > 1
        and re.fullmatch(r"template ?<[a-zA-Z0-9_ ,]+>", lines[declaration - 2]),
        "unrecognized template",
    )
    # Require direct template invocations only. No indirection, overload sets,
    # stringification, comments mentioning a name, macro arguments or substrings.
    calls = tuple(
        re.findall(r"^ +" + token + r"(<[a-zA-Z0-9_ ,]+>)\(", source, re.MULTILINE)
    )
    _require(
        calls and len(calls) + 1 == source.count(name),
        "indirect or ambiguous reference",
    )
    return declaration, calls


def detect(sources: tuple[str, ...], suffixes: tuple[str, ...]) -> Layout:
    """Discover shared names without reading a compiler message or evaluating code."""
    _require(
        type(sources) is tuple
        and 2 <= len(sources) <= 16
        and all(
            type(q) is str
            and 0 < len(q) <= 1 << 20
            and q.isascii()
            and "\0" not in q
            and "\r" not in q
            for q in sources
        ),
        "unexpected probe collection",
    )
    _require(
        type(suffixes) is tuple
        and len(suffixes) == len(sources)
        and all(type(s) is str and _SUFFIX.fullmatch(s) for s in suffixes)
        and len(set(suffixes)) == len(sources),
        "conflicting private suffixes",
    )
    totals = Counter()
    indices = []
    for source in sources:
        decls = tuple(_PRIVATE.finditer(source))
        index = {m["name"]: m for m in decls}
        _require(
            len(index) == len(decls) and index, "duplicate or missing local definition"
        )
        totals.update(index.keys())
        indices.append(index)
    groups = []
    for name, count in totals.items():
        if count == 1:
            continue
        _require(
            count == len(sources) and not _SUFFIX.search(name), "partial name collision"
        )
        _require(
            not any(name + end in src for src in sources for end in suffixes),
            "name capture",
        )
        positions = []
        calls = []
        for src, index in zip(sources, indices, strict=True):
            at, uses = _check(src, index[name], name)
            positions.append(at)
            calls.append(uses)
        _require(len(set(calls)) == 1, "unequal use sites")
        groups.append(Local(name, tuple(positions), calls[0]))
    layout = Layout(sources, suffixes, tuple(groups))
    if groups:
        rewritten = [layout.render(i) for i in range(len(sources))]
        definitions = [m["name"] for text in rewritten for m in _PRIVATE.finditer(text)]
        _require(
            len(definitions) == sum(totals.values()) == len(set(definitions)),
            "unresolved definition",
        )
    return layout
