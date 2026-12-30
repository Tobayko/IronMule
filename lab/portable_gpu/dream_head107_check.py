"""Read-only admission checks for isolated output projections. No compiler imports."""

from ironmule._experience_store import DIGEST, encode

STOCK = "639ca2fdabdfa57088a4bd0f3cd23f1ad1e2be864142ae53c979b7b4a2bda72a"


def need(ok):
    if not ok:
        raise ValueError("unverified head study")


def validate(panel, stage, identity, binary, census, stock=None):
    need((stock is None) == (stage == "stock"))
    if stage != "stock":
        need(
            type(stock) is dict
            and type(stock.get("records")) is list
            and len(stock["records"]) == 12
        )
        validate(stock, "stock", identity, STOCK, census)
    else:
        need(binary == STOCK)
    need(stage in ("stock", "checked", "exact", "timed"))
    need(
        DIGEST.fullmatch(binary)
        and encode(panel["identity"])
        == encode({**identity, "native": {**identity["native"], "libggml-cpu": binary}})
    )
    need(not identity["gpu"] and identity["threads"] == 2 and identity["blocks"] == 4)
    need(type(panel["rss_kib"]) is int and 0 < panel["rss_kib"] <= 12 * 1024 * 1024)
    arms = {"stock": [], "checked": [2], "exact": [2], "timed": [1, 2, 1, 2, 1, 1]}[
        stage
    ]
    need(len(census) == len(panel["records"]) == 12)
    need(
        len({p["prompt"] for v in census for p in v if DIGEST.fullmatch(p["prompt"])})
        == 97
    )
    for i, (n, r) in enumerate(
        zip((2, 16, 3, 14, 4, 13, 5, 10, 6, 9, 7, 8), panel["records"], strict=True)
    ):
        length = 55 if not i else 23 + i
        need(
            encode(r["case"]) == encode([10701 + i, n, length])
            and encode(r["inputs"]) == encode(census[i])
        )
        need([p["length"] for p in r["inputs"]] == [length] * n)
        for key in ("events", "logits", "tokens"):
            need(
                DIGEST.fullmatch(r[key])
                and (stock is None or stock["records"][i][key] == r[key])
            )
        need(len(r["runs"]) == len(arms))
        for mode, run in zip(arms, r["runs"], strict=True):
            count = 248320 * n
            compared = count if stage in ("checked", "timed") else 0
            need(
                all(type(v) is int for v in run)
                and len(run) == 6
                and 0 < run[1] < 120_000_000_000
                and run == [mode, run[1], count, compared, 0, 0]
            )


def assess(timed):
    need(len(timed["records"]) == 12)
    need(
        [r["case"][1] for r in timed["records"]]
        == [2, 16, 3, 14, 4, 13, 5, 10, 6, 9, 7, 8]
    )
    rows = []
    for row in timed["records"]:
        width = row["case"][1]
        need(len(row["runs"]) == 6)
        for run, mode in zip(row["runs"], (1, 2, 1, 2, 1, 1), strict=True):
            need(
                len(run) == 6
                and all(type(x) is int for x in run)
                and 0 < run[1] < 120_000_000_000
                and run == [mode, run[1], width * 248320, width * 248320, 0, 0]
            )
        a, b, aa, b2, a2, aa2 = [x[1] for x in row["runs"]]
        directions = []
        for left, candidate, right in ((a, b, aa), (a2, b2, aa2)):
            best = min(left, right)
            directions.append(
                {
                    "savings": 1 - candidate / best,
                    "control_gap": abs(left - right) / best,
                    "loss_ns": max(0, candidate - best),
                    "both": candidate < best,
                }
            )
        rows.append(
            {
                "width": width,
                "orders": directions,
                "repeated": all(r["both"] for r in directions),
            }
        )
    groups = {}
    for name, predicate in (("narrow", lambda n: n < 8), ("wide", lambda n: n >= 8)):
        selected = [r for r in rows if predicate(r["width"])]
        need(len(selected) == 6)
        groups[name] = sum(r["repeated"] for r in selected)
    return {
        "rows": rows,
        "repeated": groups,
        "all_widths": all(x == 6 for x in groups.values()),
        "integration_eligible": [k for k, v in groups.items() if v == 6],
        "serving_authorized": False,
        "adopt": False,
        "g2": False,
        "gpu_effect": None,
        "launch_authorized": False,
    }
