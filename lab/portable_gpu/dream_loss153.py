"""Cross-check the older 298-row CUPTI summaries without importing their clocks."""

import json
import re
from collections import Counter
from io import BytesIO
from zipfile import ZipFile

from ironmule._experience_store import encode, sha

from . import dream_coverage134 as cov
from .dream_match import need

KERNELS = "9b3e27725d61887abfab2aecbd7b27042f8748370d928526b9ad6a69842fb75f"
TILES = "cd4038661f0daeb1a423d6f0215dc112012f402d1bcb5a04703bac662f475a25"
HEAD = re.compile(
    r"iron_profile kernels=(\d+) gpu_ms=\d+\.\d{3} groups=(\d+) dropped=(\d+) bad_timestamps=(\d+) parse_errors=(\d+) allocation_failures=(\d+)"
)
GROUP = re.compile(r"iron_profile\s+\d+\.\d{3} ms\s+(\d+) calls (.+)")


def parse(blob):
    need(type(blob) is bytes and 0 < len(blob) <= 16384, "invalid report")
    header, *body = blob.decode("ascii").splitlines()
    m = HEAD.fullmatch(header)
    need(m, "missing profiler status")
    count, groups, *errors = map(int, m.groups())
    need(not any(errors), "recorded profiler error")
    inventory = {}
    for line in body:
        g = GROUP.fullmatch(line)
        need(g and g[2] not in inventory and int(g[1]) > 0, "invalid group")
        inventory[g[2]] = int(g[1])
    need(
        len(inventory) == groups and sum(inventory.values()) == count > 0,
        "inconsistent summary",
    )
    return inventory


def group(signature):
    """Match the two earlier consumers' deliberately different grouping rules."""
    name, grid, _ = signature
    short = re.split(r"[<(]", name, maxsplit=1)[0].rsplit(" ", 1)[-1]
    tile = "other"
    if "mul_mat_q" in name:
        fn, tail, rest = name.partition(">(")
        need(tail and rest, "unrecognized dispatch")
        tile = fn + "> grid " + "x".join(map(str, grid))
    return short, tile


def compare(signatures, aggregates):
    short, tiles = zip(*(group(s) for s in signatures), strict=True)
    return [
        {k: 4 * c for k, c in Counter(observed).items()} == expected
        for observed, expected in zip((short, tiles), aggregates, strict=True)
    ]


def audit(raw, reference, kernels, tiles):
    need(
        sha(raw) == cov.PROFILE and sha(kernels) == KERNELS and sha(tiles) == TILES,
        "different observation",
    )
    reference_waves = cov.routes._reference(reference)["waves"]
    aggregates = [parse(kernels), parse(tiles)]
    rows = []
    with ZipFile(BytesIO(raw)) as archive:
        scope = json.loads(archive.read("scope.json"))
        for label, ref in sorted(reference_waves.items()):
            panel = json.loads(archive.read(label + ".json"))
            for ordinal, (shape, b) in enumerate(
                zip(cov.trace.calls(ref), panel["batches"], strict=True)
            ):
                if shape["prompt"] != 298:
                    continue
                need(
                    shape["logits"] == 2
                    and shape["decode"] == 0
                    and all(b[k] == v for k, v in shape.items()),
                    "unexpected marker",
                )
                signatures = [panel["symbols"][idx] for _, _, idx in b["events"]]
                short, tiled = compare(signatures, aggregates)
                rows.append(
                    {
                        "label": label,
                        "marker": ordinal,
                        "count": len(signatures),
                        "order": sha(encode(signatures)),
                        "matches_30": short,
                        "matches_7": tiled,
                    }
                )
    need(len(rows) == 6, "missing 298 window")
    return {
        "series": [sha(kernels), sha(tiles)],
        "prior_groups": [len(d) for d in aggregates],
        "prior_kernels": [sum(d.values()) for d in aggregates],
        "rows": rows,
        "scope": {k: scope[k] for k in ("torch", "cuda", "model")},
        "profile": sha(raw),
        "reported_drops": [0, 0],
        "proof_of_final_read": False,
        "buffer_coverage": None,
        "historical_loss": None,
        "event_loss_excluded": False,
        "clock_transfer": None,
        "next": "pause",
        "training_labels": 0,
    }
