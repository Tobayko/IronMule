"""Prove the 7+9 schedule from FIFO and receipts, independently of the intervention.

The common HTTP and native reviewers check token identity, binding and clocks.
Here even a consistent trace fails if it ran a different experiment.
"""


def _need(ok, what):
    if not ok:
        raise ValueError(f"7+9 topology: {what}")


def validate(wave):
    try:
        return _validate(wave)
    except (KeyError, TypeError, IndexError, AttributeError) as exc:
        raise ValueError("7+9 topology: malformed receipt") from exc


def _validate(wave):
    arm, load = wave["arm"], wave["load"]
    fifo, jobs, clients, calls = (
        wave[k] for k in ("arrival", "jobs", "clients", "calls")
    )
    _need(
        arm in ("A", "X", "E", "J", "T")
        and load in ("fit", "transfer", "width", "slot")
        and wave["full"] is True
        and wave["lead"] == 7
        and wave["batches"] == 1
        and len(fifo) == len(set(fifo)) == 16
        and set(fifo) == jobs.keys() == clients.keys(),
        "cohort",
    )

    def width(k):
        return clients[k]["prompt"]

    slots = sorted(fifo[:7], key=width) + fifo[7:]
    short = 3 if load == "slot" else 4
    follower = 26 if load in ("width", "slot") else 55
    _need(
        list(map(width, slots)) == [26] * short + [55] * (7 - short) + [follower] * 9,
        "widths",
    )
    work = [jobs[k] for k in slots]
    for i, job in enumerate(work):
        _need(job["slot"] == i and job["batch"] == 0, "FIFO placement")
        _need(job["reason"] == "eos" and len(job["tokens"]) == 6, "decode horizon")

    # Pair only adjacent equal widths, keeping the odd member for last.
    left = slots[6] if short == 4 else slots[2]
    leaders = [k for k in slots[:7] if k != left]
    prefill = [leaders[i : i + 2] for i in range(0, 6, 2)]
    if arm in ("A", "X"):
        route = "control"
    elif arm == "E":
        route = "staged"
    elif left != slots[6]:
        route = "nonadjacent"
    elif width(left) != width(slots[7]):
        route = "incompatible"
    else:
        route = "paired" if arm == "J" else "separate"

    exposed = route in ("paired", "separate")
    n = 8 if exposed else 7
    if route == "paired":
        prefill.append([left, slots[7]])
    else:
        prefill.append([left])
        if exposed:
            prefill.append([slots[7]])
    boundary = len(prefill)
    prefill.extend(slots[i : i + 2] for i in range(n, 16, 2))
    # Only the previous active set decodes alongside the last prefill wave.
    # Four shared steps bring it to EOS. The tail has one more step left.
    steps = [slots[:n]] + [slots] * 4 + [slots[n:]]
    _need([c[4] for c in calls] == prefill + steps, "native schedule")

    def admitted(lo, hi, after, before):
        _need(all(after < j["admit"] < before for j in work[lo:hi]), "admission window")

    admitted(0, 7, 0, calls[0][1])
    if exposed:
        admitted(7, 8, max(j["ticks"][0] for j in work[:6]), calls[3][1])
    admitted(n, 16, max(j["ticks"][0] for j in work[:n]), calls[boundary][1])
    return {
        "route": route,
        "first_decode": n,
        "prefill_calls": len(prefill),
        "pairs": sum(len(g) == 2 for g in prefill),
        "first_follower_ns": next(c[1] for c in calls if slots[7] in c[4]),
    }
