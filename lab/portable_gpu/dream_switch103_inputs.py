"""Rebind individually timed A6000 waves to the original V92 receipts."""

from decimal import Decimal
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_utility_inputs as u
from . import dream_utility_memory as old

need = u.need
PREVIOUS = old.PINS["data.json"]
ACTIONS = u.mirror.ACTIONS


def waves(sample):
    mixed = sample["mixed"]
    extra = mixed["stagger"]
    need(mixed["split"] == [2, 10] and extra["split"] == 7, "unexpected stagger order")
    first = sample["first_ms"] + mixed["first_ms"] + [extra["first_ms"]]
    elapsed = sample["elapsed"] + mixed["elapsed"] + [extra["elapsed"]]
    need(
        [len(x) for x in first] == [2, 2, 4, 4, 8, 8, 16, 16, 16, 16, 16, 16, 16]
        and len(elapsed) == 13,
        "unpaired timings",
    )
    return [[max(x), y] for x, y in zip(first, elapsed, strict=True)]


def unpack(screen, parent, prior):
    pair = u.mirror.extract(screen, parent)
    need(
        encode(pair) == encode([prior["first"], prior["reverse"]]),
        "different V92 device timing",
    )
    records = screen["rows"][:14]
    samples = [r["sample"] for r in records]
    need(
        encode(u.mirror._cost(samples[0])) == encode(prior["open"])
        and encode(u.mirror._cost(samples[-1])) == encode(prior["close"]),
        "control shift",
    )
    outputs = [
        (
            s["digest"],
            s["mixed"]["digest"],
            s["mixed"]["stagger"]["digest"],
            s["compact"],
        )
        for s in samples
    ]
    need(len(set(outputs)) == 1, "output or dispatch drift")
    order = []
    for r in records[1:-1]:
        plan = r["plan"]
        need(
            plan["burst"] == 1
            and plan["gather"] == 0
            and len(set(plan["stripe_map"])) == 1,
            "changed protocol",
        )
        order.append(ACTIONS.index((plan["stripe_map"][0], plan["packed"])))
    need(
        sorted(order[:6]) == list(range(6)) and order[:6] == order[6:][::-1],
        "nonmirrored settings",
    )
    first = [waves(samples[1 + order.index(i)]) for i in range(6)]
    reverse = [waves(samples[12 - order.index(i)]) for i in range(6)]
    need(
        [sum(Decimal(str(y)) for _, y in w) for w in first]
        == list(map(Decimal, prior["ms"])),
        "different wave budget",
    )
    return {
        "first": first,
        "reverse": reverse,
        "open": waves(samples[0]),
        "close": waves(samples[-1]),
        "order": order[:6],
        "output": sha(encode(outputs[0])),
        "layout": sha(encode(screen["layout"])),
    }


def extract(root):
    original = u.extract(root)
    need(sha(encode(original) + b"\n") == PREVIOUS, "V92 projection changed")
    links = u.http.inputs()["main"]
    cards = []
    for name, blocks in zip(u.ORDER, original["cards"], strict=True):
        folder = root / ("mixed-" + name) / "analysis"
        pin = links["mixed-" + name]
        index = u.history._json(
            u._pinned(root / "mixed-training/inputs.json", u.clock.INDEX)
        )
        measured = u.history._json(
            u._pinned(
                folder / "measurement.json", u.WIDTH if name == "width" else index[name]
            )
        )
        raw = u._pinned(
            folder / "last.zip", pin, u.history.generation_bundle._MAX_TOTAL
        )
        with ZipFile(BytesIO(raw)) as z:
            stamps = sorted(
                {
                    int(k.split("/")[0])
                    for k in z.namelist()
                    if k.endswith("/screen.json")
                }
            )
            need(len(stamps) in (3, 4), "missing original screens")
            card = [
                unpack(
                    u.history._json(z.read(f"{t}/screen.json")), measured["scope"], b
                )
                for t, b in zip(stamps[-3:], blocks, strict=True)
            ]
        cards.append(card)
    return {
        "cards": cards,
        "source": PREVIOUS,
        "actions": [list(a) for a in ACTIONS],
        "families": list(u.ORDER),
    }
