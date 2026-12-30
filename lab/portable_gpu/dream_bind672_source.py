"""Specialize the private probe namespace without changing any production arm."""

from dataclasses import asdict, dataclass
from functools import lru_cache

from ironmule import trial_symbols as binder
from ironmule._experience_store import sha

from . import dream_pairs480_build as pipeline
from . import dream_scale665_cuda as scale
from . import dream_uniform669_cuda as uniform
from .dream_match import need
from .dream_pairs494_counters import same

PLAN = "104a3cfcb760160a5b65de46a63df45b7d4a1230efe7716ca5ee6eccdbf390c9"
FAILED = "607d55028c5cdeb8905bbde4ede5a470a3aa531f2ab8c14a28810f479c33bc77"
ARMS = ("665", "669")
TARGET = {"665": "672", "669": "673"}
BEFORE = {
    "665": "1b33327ce8057aa2cf46018951ea8adc38d20a372ba4bcb22028969432c93ca2",
    "669": "29c8d9b4620a2c0ae4c3459bc362652736d1bbc0912c6dff955d36328c174ad9",
}
UNIT = pipeline.INSTANTIATION
POLICY = {"service": False, "grant": False, "device": False, "confirmation": False}


def evidence(plan, unit):
    """Match source coordinates without interpreting text in a diagnostic."""
    need(
        type(unit) is bytes and sha(unit) in BEFORE.values(), "different original unit"
    )
    names = [b.name for b in plan.bindings]
    need(len(plan.sources) == 8 and len(names) == 2, "unknown collision set")
    joined = "\n".join(plan.sources)
    prefix, sep, tail = unit.decode("ascii").partition(joined)
    need(
        sep
        and joined not in tail
        and len(prefix) < 1024
        and "#" not in tail
        and not any(k in prefix + tail for k in names),
        "unbound probes",
    )
    lines = unit.decode("ascii").split("\n")
    result = []
    prev = {}
    current = prefix.count("\n")
    for slot, source in enumerate(plan.sources):
        for local in plan.bindings:
            name = local.name
            row = current + local.definitions[slot]
            need(
                lines[row - 1].endswith(" void " + name + "(")
                and lines[row - 2].startswith("template"),
                "bad definition site",
            )
            if slot:
                result.append((row, name, prev[name]))
            prev[name] = row - 1
        current += source.count("\n") + 1
    need(result == sorted(result) and len(result) == 14, "incorrect definition order")
    return tuple(result)


def expected(positions):
    path = "/src/" + UNIT
    text = ""
    for line, name, prior in positions:
        text += (
            f'{path}({line}): error: function template "{name}" has already been defined (previous definition at line {prior})\n'
            f"  static __attribute__((device)) __inline__ __attribute__((always_inline)) void {name}(\n"
            + " " * 80
            + "^\n\n"
        )
    return (
        text + f'{len(positions)} errors detected in the compilation of "{path}".\n'
    ).encode("ascii")


def diagnosis(plan, unit, receipt):
    need(sha(unit) == BEFORE["665"], "no such compiler run")
    positions = evidence(plan, unit)
    need(
        type(receipt) is bytes
        and receipt == expected(positions)
        and sha(receipt) == FAILED,
        "non-matching diagnostics",
    )
    return dict(
        matches=len(positions),
        locations=positions,
        compiler=FAILED,
        prior=sha(unit),
        edits_from_message=0,
        eligible=False,
        **POLICY,
    )


@lru_cache(maxsize=2)
def resolution(tag, base):
    need(tag in ARMS and type(base) is bytes, "no certificate")
    old = {"665": scale, "669": uniform}[tag]
    probes = tuple(old.probe(a, base) for a in old.arms())
    labels = tuple("_z" + tag + a.key for a in old.arms())
    plan = binder.detect(probes, labels)
    need(
        len(plan.bindings) == 2
        and sorted(len(d.uses) for d in plan.bindings) == [1, 2],
        "unstudied collisions",
    )
    revised = tuple(plan.render(i) for i in range(len(probes)))
    need(not binder.detect(revised, labels).bindings, "unresolved symbol")
    return plan


@dataclass(frozen=True, slots=True)
class VariantSet:
    tag: str

    def __post_init__(self):
        need(type(self.tag) is str and self.tag in ARMS, "unregistered family")

    @property
    def old(self):
        return {"665": scale, "669": uniform}[self.tag]

    def arms(self):
        return self.old.arms()

    def parent(self, a, base):
        return self.old.parent(a, base)

    def header(self, a, base):
        return self.old.header(a, base)

    def proof(self, a):
        return self.old.proof(a)

    def symbol(self, a):
        return self.old.symbol(a)

    def changes(self, a, before):
        return self.old.changes(a, before)

    def restore(self, a, after):
        return self.old.restore(a, after)

    def select(self, prior):
        return self.old.select(prior)

    def probe(self, arm, base):
        need(type(arm) is self.old.Variant, "wrong arm")
        return resolution(self.tag, base).render(arm.index)

    def prepare(self, base, stock, raw):
        initial, recipe, old = self.old.prepare(base, stock, raw)
        final, steps, new = self.old.basis.build.prepare(base, stock, raw, self)
        need(
            initial[UNIT] != final[UNIT]
            and old["source"] == BEFORE[self.tag] == sha(initial[UNIT])
            and initial | {UNIT: final[UNIT]} == final
            and steps == recipe,
            "altered non-probe code",
        )
        same(old["arms"], new["arms"])
        layout = resolution(self.tag, base)
        joined = "\n".join(layout.sources).encode("ascii")
        rewritten = "\n".join(layout.render(i) for i in range(8)).encode("ascii")
        need(
            initial[UNIT].count(joined) == final[UNIT].count(rewritten) == 1
            and final[UNIT].replace(rewritten, joined) == initial[UNIT],
            "unaccounted unit change",
        )
        for a in self.arms():
            left = old["entries"][a.key]
            right = new["entries"][a.key]
            same(left | {"sample": right["sample"]}, right)
            need(
                left["sample"] != right["sample"] and left["body"] == right["header"],
                "different production arm",
            )
        return final, steps, new


def fact(tag, base, origin, new, report):
    plan = resolution(tag, base)
    positions = evidence(plan, origin)
    need(sha(new) == report["source"] and sha(origin) == BEFORE[tag], "source mismatch")
    entries = report["entries"]
    for i, probe in enumerate(plan.sources):
        body = plan.render(i)
        need(
            origin.count(probe.encode()) == new.count(body.encode()) == 1
            and sha(body.encode()) == entries[str(i)]["sample"]
            and plan.reverse(body, i) == probe,
            "foreign private call",
        )
    return dict(
        source=sha(origin),
        revised=sha(new),
        family=tag,
        unit=TARGET[tag],
        matched=positions,
        edits=sum(len(q.uses) + 1 for q in plan.bindings) * 8,
        bindings=[asdict(x) for x in plan.bindings],
        production={k: v["header"] for k, v in entries.items()},
        detected_before_compiler=tag == "669",
        **POLICY,
    )
