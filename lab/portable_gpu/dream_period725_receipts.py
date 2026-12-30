"""Cross-check isolated paired host receipts against fixed inputs and an oracle.

Each reader consumes one immutable journal, in experiment order. The caller
must supply a previously captured seal per depth, a common set of process
identities, independently rebuilt packing inputs, routes and predictions.
This verifier does not execute programs or handle production state.
"""

from __future__ import annotations

import json
from collections import Counter

from ironmule._experience_store import encode, sha

from . import dream_holdout677_batch as baseline
from . import dream_period681_audit as workers
from . import dream_period724_holdout as pred
from .dream_match import need
from .dream_pairs494_counters import digest, same, unpack

CONTRACT = "900f0aed32813ba05597d4b7163cf3c3f9dba98bf64b96765e002618ab7f2d76"
INVENTORY = "4bf804cf3dd707c11553fdd68cc5b69435844cdd509b6e440311d91c402fc815"
SHADOW = pred.audit.host.reader.full.builder.DENY
PACK = pred.audit.host.packing
EMPTY = sha(b"")


def events(raw, depth, anchor, seal):
    """Reject alternate encodings, forked chains, broken clocks and torn tails."""
    need(
        type(raw) is bytes
        and 0 < len(raw) <= 16 << 20
        and raw.endswith(b"\n")
        and type(depth) is int
        and depth in range(3)
        and digest(anchor)
        and digest(seal),
        "invalid journal boundary",
    )
    prior, clock = anchor, 0
    output = []
    for index, line in enumerate(raw.splitlines(keepends=True)):
        need(0 < len(line) <= 8192 and index < 8192, "unbounded event")
        record = json.loads(line)
        need(
            type(record) is dict
            and type(record.get("kind")) is str
            and type(record.get("t")) is int
            and clock < record["t"]
            and record.get("kind") != "technical_failure",
            "failed or nonmonotone run",
        )
        expected = {
            "depth": depth,
            "prior": prior,
            "index": index,
            "kind": record["kind"],
            "t": record["t"],
            "body": record.get("body"),
        }
        need(line == encode(expected) + b"\n", "noncanonical event or broken link")
        output.append((record["kind"], record["body"], clock, record["t"]))
        prior, clock = sha(line), record["t"]
    need(
        prior == seal and output[0][0] == "start" and output[-1][0] == "end",
        "incomplete or unsealed journal",
    )
    return output


def pair(receipts, specs, before, after, seen):
    """Account for two fresh exits inside the declared measurement interval."""
    need(type(receipts) is list and len(receipts) == len(specs) == 2, "missing arm")
    charges = Counter()
    fresh = set()
    for ticket, (label, tag, image, inputs, answer) in zip(
        receipts, specs, strict=True
    ):
        need(
            type(ticket) is dict
            and label in ("pack", "reader", "control")
            and digest(image)
            and digest(inputs)
            and digest(answer)
            and type(ticket.get("start")) is type(ticket.get("end")) is int
            and before < ticket["start"] < ticket["end"] < after
            and type(ticket.get("monitor")) is str,
            "overlap or invalid receipt",
        )
        step = ticket["step"]
        monitor = ticket["monitor"].encode("ascii")
        cmd = ["/bin198/host"] + ([] if label == "pack" else ["probe"])
        same(
            ticket,
            {
                "step": step,
                "monitor": ticket["monitor"],
                "start": ticket["start"],
                "end": ticket["end"],
                "payload": inputs,
                "code": image,
                "label": label,
            },
        )
        pid = workers.isolated(tag, cmd, answer, step, monitor, seen)
        need(
            pid not in fresh and step["elapsed_ns"] <= ticket["end"] - ticket["start"],
            "duplicate process or inflated elapsed time",
        )
        before = ticket["end"]
        fresh.add(pid)
        charges[label] += step["elapsed_ns"]
    seen.update(fresh)
    return charges


def expected_metrics(cases, answers, plan, forecast, costs):
    """Rebuild the complete observer summary without trusting stored deltas."""
    samples = []
    for case, truth in zip(cases, answers, strict=True):
        prior, delta = costs[case.width]
        samples.append(
            {
                "sample": case.info(),
                "reference": sha(truth),
                "words": case.width * 1024,
                "prior": prior,
                "delta": delta,
            }
        )
    return dict(
        control=plan["stdout"],
        reader=forecast["stdout"],
        samples=samples,
        performance=None,
        **SHADOW,
    )


class Journal:
    def __init__(self, raw, depth, seal, seen):
        self.items = iter(events(raw, depth, CONTRACT, seal))
        self.depth, self.seal, self.seen = depth, seal, seen
        self.begin = self._expect("start", {"depth": depth, "contract": CONTRACT})
        self.costs = Counter()
        self.offset = 0
        self.index = depth
        self.jobs = self.words = 0
        self.control_first = 0

    def _take(self, kind):
        entry = next(self.items, None)
        need(entry is not None and entry[0] == kind, "missing or reordered event")
        return entry[1:]

    def _expect(self, kind, expected):
        value, _, t = self._take(kind)
        same(value, expected)
        return t

    def packed(self, original):
        start = self.offset
        n = min(6, 256 - start)
        need(
            n > 0
            and type(original) is bytes
            and len(original) == n * pred.audit.host.PAIR,
            "missing weight pair",
        )
        form = pred.audit.host.FORM
        converted = PACK.independent(form, original)
        request = {
            "offset": start,
            "total": n,
            "before": sha(original),
            "after": sha(converted),
            "forward": sha(PACK.wrap(form, False, original)),
            "inverse": sha(PACK.wrap(form, True, converted)),
        }
        self._expect("pack", request)
        tag = f"pack725x{self.depth}x{start}"
        specs = [
            ("pack", tag + "f", EMPTY, request["forward"], request["after"]),
            ("pack", tag + "r", EMPTY, request["inverse"], request["before"]),
        ]
        receipts, before, after = self._take("packed")
        self.costs.update(pair(receipts, specs, before, after, self.seen))
        self.offset += n
        return converted

    def _measure(self, job, forecast, expected):
        ordinal = job["ordinal"]
        first = ordinal % 2 == 0
        order = ["control", "reader"] if first else ["reader", "control"]
        self._expect(
            "invocation",
            {
                "index": self.index,
                "ordinal": ordinal,
                "proposal": forecast,
                "order": order,
            },
        )
        value, before, after = self._take("measured")
        same(
            value,
            {
                "ordinal": ordinal,
                "receipts": value["receipts"],
                "metrics": sha(encode(expected)),
            },
        )
        specs = []
        for label in order:
            arm, images = (
                (job, baseline.IMAGES)
                if label == "control"
                else (forecast, pred.audit.host.PAGES)
            )
            specs.append(
                (
                    label,
                    f"qwen725x{ordinal}{label}",
                    images[job["kind"]],
                    arm["vectors"],
                    arm["stdout"],
                )
            )
        self.costs.update(pair(value["receipts"], specs, before, after, self.seen))
        self.jobs += 1
        self.words += job["words"]
        self.control_first += int(first)

    def graph(self, stamp, invocations, raw, costs):
        """Check predictions built from both operand streams in the calling pass."""
        i = self.index
        need(
            self.offset == 256 and i < baseline.LAYERS and stamp["proof"]["index"] == i,
            "unexpected graph or missing conversion",
        )
        self._expect("graph", {"index": i, "signature": stamp["proof"]})
        base, delta = Counter(), Counter()
        frames = []
        for job, (cases, truths, forecast) in zip(
            stamp["jobs"], invocations, strict=True
        ):
            baseline.validate(job)
            need(
                job["index"] == i
                and forecast["parent"] == sha(encode(job))
                and job["widths"] == [case.width for case in cases]
                and job["answers"] == sha(b"".join(truths)),
                "changed control or reference",
            )
            expected = expected_metrics(cases, truths, job, forecast, costs)
            self._measure(job, forecast, expected)
            frames.append(expected)
            for record in expected["samples"]:
                base.update(record["prior"])
                delta.update(record["delta"])
        self._expect(
            "complete",
            {"index": i, "jobs": self.jobs, "words": self.words, "output": sha(raw)},
        )
        expected = dict(
            index=i, base=dict(base), delta=dict(delta), frames=frames, **SHADOW
        )
        need(unpack(raw) == encode(expected), "unverified frame or total")
        self.index += 3
        return {"base": dict(base), "delta": dict(delta)}

    def finish(self):
        end, _, last = self._take("end")
        elapsed = last - self.begin
        need(
            self.index == self.depth + baseline.LAYERS
            and self.offset == 256
            and self.words == baseline.witness.WORDS // 3
            and type(end["peak_kib"]) is int
            and 0 < end["peak_kib"] <= 6 << 20
            and type(end["cpu_ns"]) is int
            and 0 < end["cpu_ns"] <= elapsed
            and set(self.costs) == {"pack", "control", "reader"}
            and 0 < sum(self.costs.values()) < elapsed
            and next(self.items, None) is None,
            "incomplete layer or invalid CPU accounting",
        )
        same(
            end,
            {
                "jobs": self.jobs,
                "words": self.words,
                "children": 86 + 2 * self.jobs,
                "cpu_ns": end["cpu_ns"],
                "peak_kib": end["peak_kib"],
            },
        )
        return dict(
            depth=self.depth,
            seal=self.seal,
            control_first=self.control_first,
            interval_ns=elapsed,
            workers_ns=dict(self.costs),
            **end,
        )
