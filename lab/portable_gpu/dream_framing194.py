"""Replay a sealed six-pass observer series. This cannot authorize a live run."""

from dataclasses import dataclass

from ironmule._experience_store import DIGEST, encode, sha

from . import dream_cohort193 as cohort
from .dream_match import need

reader = cohort.reader


def valid(value):
    return type(value) is str and DIGEST.fullmatch(value) and value != "0" * 64


@dataclass(frozen=True)
class Scope:
    challenge: str
    device: str
    build: str
    track: tuple

    def anchor(self, label, index, inputs, reference):
        need(
            type(index) is int
            and index >= 0
            and type(label) is str
            and bool(label)
            and type(inputs) is list
            and bool(inputs)
            and all(valid(i) for i in inputs)
            and type(reference) is bytes
            and bool(reference)
            and all(valid(x) for x in (self.challenge, self.device, self.build))
            and type(self.track) is tuple
            and len(self.track) == 5
            and self.track[0] == 0
            and all(type(x) is int and 0 <= x < 2**63 for x in self.track)
            and min(self.track[3:]) > 0,
            "unbound scope",
        )
        return sha(
            encode(
                [
                    "cohort193",
                    self.challenge,
                    self.device,
                    self.build,
                    list(self.track),
                    label,
                    index,
                    inputs,
                    sha(reference),
                ]
            )
        )


@dataclass(frozen=True)
class Pass:
    role: str
    wall: tuple
    raw: bytes
    packet: bytes

    def commit(self, previous, i):
        """For the separate supervisor. Never trust a digest from the worker."""
        need(
            valid(previous)
            and type(i) is int
            and 0 <= i < 6
            and self.role == reader.steps[i]
            and type(self.raw) is bytes
            and 0 < len(self.raw) < 64 << 20
            and type(self.packet) is bytes
            and len(self.packet) < 8 << 20
            and bool(self.packet) == (self.role == "B")
            and type(self.wall) is tuple
            and len(self.wall) == 4
            and all(type(x) is int and 0 < x < 2**63 for x in self.wall),
            "pass contract",
        )
        start, left, right, stop = self.wall
        need(start <= left < right <= stop, "inverted wall")
        return sha(
            encode(
                [
                    previous,
                    i,
                    self.role,
                    list(self.wall),
                    sha(self.raw),
                    sha(self.packet),
                ]
            )
        )


def contrasts(passes):
    """Signed B minus each control. Never transfer B routing into a control."""
    out = []
    for b, a, aa in ((1, 0, 2), (3, 4, 5)):
        for baseline in (a, aa):
            trial, ref = passes[b], passes[baseline]
            need(len(trial["costs"]) == 39 and not ref["costs"], "mixed roles")
            left, right = trial["clock"], ref["clock"]
            delta = {
                k: left[k] - right[k]
                for k in ("span_ns", "other_ns", "gap_ns", "observer_ns")
            }
            delta["suffix_ns"] = sum(left["suffix"]) - sum(right["suffix"])
            roles = {}
            for role in cohort.positions.ROLES:
                roles[role] = [
                    [x - y for x, y in zip(p, q, strict=True)]
                    for p, q in zip(
                        left["roles"][role], right["roles"][role], strict=True
                    )
                ]
            tracked = sum(sum(row) for values in roles.values() for row in values)
            need(
                tracked + sum(v for k, v in delta.items() if k != "span_ns")
                == delta["span_ns"],
                "inconsistent contrast",
            )
            out.append(
                {
                    "trial": b,
                    "control": baseline,
                    "changes_ns": delta,
                    "stages_ns": roles,
                    "wall_delta_ns": trial["wall_ns"] - ref["wall_ns"],
                }
            )
    return out


def verify(profile, reference, scope, label, index, inputs, frames, expected):
    """The final digest must come from outside the six immutable records."""
    need(
        type(scope) is Scope
        and type(frames) is tuple
        and len(frames) == 6
        and all(type(f) is Pass for f in frames)
        and valid(expected),
        "missing supervisor commitment",
    )
    anchor = scope.anchor(label, index, inputs, reference)
    tip = anchor
    last = 0
    for i, frame in enumerate(frames):
        tip = frame.commit(tip, i)
        need(frame.wall[0] >= last, "overlapping passes")
        last = frame.wall[-1]
    need(tip == expected, "different supervisor commitment")
    series = reader.Series(profile, reference, label, index, anchor, inputs)
    results = []
    for frame in frames:
        key = series.key()
        series.add(frame.role, frame.raw, frame.packet)
        item = cohort.join(
            series, key, frame.raw, frame.packet, series.proofs[-1], scope.track
        )
        start, left, right, stop = frame.wall
        need(item["clock"]["span_ns"] <= right - left, "outside host envelope")
        item.update(wall_ns=stop - start, setup_ns=left - start, finish_ns=stop - right)
        results.append(item)
    prior = series.finish()
    need(
        results[1]["identity"] == results[3]["identity"]
        and results[1]["costs"] == results[3]["costs"],
        "changing maps",
    )
    return {
        "passes": results,
        "comparison": contrasts(results),
        "sealed": expected,
        "legacy": sha(encode(prior)),
        "device_execution_attested": False,
        "event_loss_excluded": False,
        "service_qualified": False,
        "training_labels": 0,
    }
