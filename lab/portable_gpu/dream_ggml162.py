"""Independent, complete receipt checks for the model-free two-worker study."""

from collections import Counter
from itertools import pairwise

from . import dream_charge117 as rates
from . import dream_worker160 as workers
from .dream_match import need

FIRST = ((16101, 110), (16103, 97), (16109, 123))
FRESH = ((16301, 110), (16307, 101), (16319, 119))


def plan(stage):
    second = stage in ("fresh", "validation", "ablation")
    phase, modes = {
        "stock": (0, "0"),
        "old": (1, "0"),
        "check": (2, "012"),
        "profile": (3, "0" + "010100" + "020200"),
        "fresh": (0, "0"),
        "validation": (2, "0123"),
        "ablation": (3, "2" + "232322" + "010100" + "020200"),
    }[stage]
    for seed, n in FRESH if second else FIRST:
        yield (
            seed,
            n,
            phase,
            modes + ("141151" if stage in ("profile", "ablation") and n == 110 else ""),
        )


def schedule(stage):
    return "".join(
        f"{seed} {n} {phase} {arms}\n" for seed, n, phase, arms in plan(stage)
    )


def clock_valid(stamps):
    need(
        all(len(x) == 3 and 0 < x[0] <= x[2] and x[1] > 0 for x in stamps)
        and all(a[2] <= b[0] and a[1] <= b[1] for a, b in pairwise(stamps)),
        "nonmonotone clock",
    )
    try:
        rates.bound(stamps)
    except ValueError as exc:
        if "inconsistent CPU charge" not in str(exc):
            raise
        return False
    return True


def lane(row, h, who, node):
    _seed, n, _, _, kind = h[:5]
    active = node < 6
    need(
        row[:2] == [who, node] and len(row) == 2 + 4 * active + 42 * bool(kind),
        "crossed or incomplete worker",
    )
    d = {}
    if active:
        arm, begin, start, stop = row[2:6]
        need(
            arm == 1 and h[-2] <= begin <= start < stop <= h[-1],
            "changed arithmetic or clocks",
        )
        d.update(begin=begin, start=start, stop=stop)
    if not kind:
        return d
    z = row[-42:]
    width = n if active else 2
    quant = (width + 1 - who) // 2 if kind == 3 else (1 - who) * width
    need(
        z[:9]
        == [
            h[-3],
            kind,
            node,
            who,
            width,
            h[5 + who],
            h[7 + who],
            quant,
            (1 - who) * 8 * width,
        ],
        "stale session or wrong division",
    )
    samples = [z[k : k + 3] for k in range(9, 30, 3)]
    before, after = z[30:35], z[35:40]
    need(h[-2] <= samples[0][0] and samples[3][2] <= h[-1], "outside graph")
    detailed = kind in (1, 4, 5)
    need(
        (detailed and min(before[:4]) >= 0 and before[-1] >= -1)
        or (not detailed and before == after == [0] * 5),
        "wrong counter channel",
    )
    d.update(samples=samples[: 7 if active else 4], quantized=quant)
    d["feasible"] = clock_valid(d["samples"])
    if not active:
        need(not any(z[21:30] + z[35:]), "unexpected tail treatment")
        return d
    need(
        samples[3][2] <= begin <= samples[4][0] <= samples[4][2] <= start
        and stop <= samples[5][0]
        and samples[6][2] <= h[-1],
        "unbracketed operation",
    )
    if detailed:
        d["aux"] = workers.decode(samples[0] + before, samples[6] + after)
    if node == 1 and kind == 4 + who:
        need(
            start <= z[-2] < z[-1] <= stop and z[-1] - z[-2] >= 12000000,
            "missing delay",
        )
    else:
        need(z[-2:] == [0, 0], "unexpected delay")
    return d


def check_graph(h, rows):
    data = [[lane(rows[i * 8 + j], h, i, j) for j in range(8)] for i in range(2)]
    end = h[-2]
    all_samples = [[], []]
    for j in range(8):
        pair = [lane_[j] for lane_ in data]
        if h[4]:
            times = [d["samples"] for d in pair]
            need(
                end <= min(s[0][0] for s in times)
                and max(s[2][2] for s in times) <= min(s[3][0] for s in times),
                "preparation barrier",
            )
            if j < 6:
                need(
                    max(d["begin"] for d in pair) <= min(s[4][0] for s in times)
                    and max(s[5][2] for s in times) <= min(s[6][0] for s in times),
                    "evaluation barrier",
                )
            end = max(s[-1][2] for s in times)
            for i, s in enumerate(times):
                all_samples[i].extend(s)
        if j < 6:
            need(
                max(x["begin"] for x in pair) <= min(x["start"] for x in pair),
                "crossed begin",
            )
            if not h[4]:
                need(end <= min(x["begin"] for x in pair), "overlapping nodes")
                end = max(x["stop"] for x in pair)
    if h[4]:
        for stamps in all_samples:
            clock_valid(stamps)
    return data


def parse(raw, stage):
    need(
        type(raw) is bytes and 0 < len(raw) < 2**21 and raw.endswith(b"\n"),
        "incomplete log",
    )
    it = iter(raw.decode("ascii").splitlines())

    def line(prefix):
        s = next(it, "")
        need(s.startswith(prefix + " ") and len(s) < 2048, "truncated or crossed block")
        values = list(map(int, s.split()[1:]))
        need(s == prefix + " " + " ".join(map(str, values)), "noncanonical telemetry")
        return values

    result = []
    owner = None
    last = 0
    thread_time = [0, 0]
    for seed, n, phase, modes in plan(stage):
        for trial, kind in enumerate(map(int, modes)):
            h = line("G")
            need(
                len(h) == 13
                and h[:5] == [seed, n, phase, trial, kind]
                and 0 < h[5] != h[6] > 0
                and 0 <= h[7] < h[8]
                and h[9] == (6 * n + 4) * 8 * 512 * 4
                and h[10] == seed * 1000 + phase * 100 + trial + 1
                and last < h[11] < h[12],
                "different trial",
            )
            if owner is None:
                owner = h[5:9]
            need(owner == h[5:9], "changed worker team")
            last = h[-1]
            data = check_graph(h, [line("R") for _ in range(16)]) if phase else []
            if kind:
                for i, worker in enumerate(data):
                    need(
                        thread_time[i] <= worker[0]["samples"][0][1],
                        "rolled back CPU time",
                    )
                    thread_time[i] = worker[-1]["samples"][-1][1]
            result.append(
                {
                    "seed": seed,
                    "width": n,
                    "kind": kind,
                    "trial": trial,
                    "ticket": h[10],
                    "wall": h[12] - h[11],
                    "data": data,
                }
            )
    need(next(it, None) is None, "trailing input")
    return result


def detail(row):
    """Use one wall partition per graph and keep all per-lane counters separate."""
    need(row["kind"], "no detailed stamps")
    stats = Counter()
    by_node = []
    for j in range(6):
        pair = [worker[j] for worker in row["data"]]
        a, b = [d["samples"] for d in pair]
        entry = min(a[0][0], b[0][0])
        ready = max(a[2][2], b[2][2])
        start = min(d["start"] for d in pair)
        end = max(d["stop"] for d in pair)
        after = max(a[6][2], b[6][2])
        parts = {
            "prepare": ready - entry,
            "sync": start - ready,
            "evaluate": end - start,
            "post": after - end,
        }
        need(min(parts.values()) >= 0, "overlap")
        stats.update(parts)
        quant = [s[1][2] - s[0][0] for s in (a, b)]
        wait = [s[3][2] - s[2][0] for s in (a, b)]
        finish = [s[6][2] - s[5][0] for s in (a, b)]
        bounds = []
        for d in pair:
            stamps = d["samples"]
            x, y = stamps[4:6]
            # Test only the local bracket for this bound. Keep any rate
            # conflict elsewhere in the graph separately.
            bounds.append(rates.bound([x, y]) if clock_valid([x, y]) else None)
        by_node.append(
            {
                "wall": parts,
                "quant": quant,
                "prepare_barrier": wait,
                "finish_barrier": finish,
                "uncharged_eval": bounds,
                "local_conflicts": sum(not d["feasible"] for d in pair),
            }
        )
    stats["other"] = row["wall"] - stats.total()
    need(stats["other"] >= 0 and stats.total() == row["wall"], "double count")
    return {"wall": dict(stats), "nodes": by_node}
