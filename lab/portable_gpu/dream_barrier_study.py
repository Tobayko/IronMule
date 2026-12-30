"""Reproduce the CPU counterexperiment offline. No service state is touched."""

from ironmule._experience_store import encode, sha

from . import dream_barrier_audit as audit

need = audit.need
review = audit.evidence.review


def read(name):
    pins = {
        "serial": audit.evidence.collect.SERIAL,
        "http": audit.evidence.PINS["http.json"],
        "worker": audit.PIN,
    }
    path = audit.p.ROOT / "results" / f"epyc-barrier-{name}-20261226.json"
    raw = audit.evidence.pinned(path.parent, path.name, pins[name])
    data = audit.evidence.training_history._json(raw)
    need(encode(data) + b"\n" == raw, "noncanonical data")
    return data


def split(report):
    """Use one maximum per wave. Keep the two placebo arms paired, too."""
    out = []
    for block in report["blocks"]:
        roles = block["roles"]
        f = roles["F"]
        observed = f["trace"]
        anchor = observed["last_prompt_return_ns"]
        need(
            observed["finished_at_return"] == 0
            and 0 < observed["native_after_return_ns"] <= f["last_done_ns"] - anchor,
            "missing native interval",
        )
        row = {
            "panel": block["panel"],
            "lead": block["lead"],
            "after_native_ns": observed["native_after_return_ns"],
            "after_total_ns": f["last_done_ns"] - anchor,
            "contrasts": {},
        }
        for a, b in ("FA", "FX", "AX"):
            left, right = roles[a], roles[b]
            first = left["last_engine_first_ns"] - right["last_engine_first_ns"]
            end = left["last_done_ns"] - right["last_done_ns"]
            row["contrasts"][a + b] = {
                "checkpoint_ns": first,
                "end_ns": end,
                "residual_ns": end - first,
                "larger_residual": abs(end - first) > abs(first),
            }
        out.append(row)
    return out


def replay():
    serial, http, worker = map(read, ("serial", "http", "worker"))
    report = review.assess(http, serial, archived=True)
    result = audit.assess(worker, http, serial, archived=True)
    need(
        sha(encode(report))
        == "ee14a7c6103ad29db896511e7fe918bd18ead0d3da74e5be35268b2ace508cdd"
        and sha(encode(result))
        == "5be266c3bda3e0a0bbebb0105ed50b95ffbead85fa25681946c58c894d37990a",
        "replay drift",
    )
    return {
        "http": report["answers"],
        "worker": result["answers"],
        "matched_http": report["matches"],
        "worker_no_loss": result["no_loss_cells"],
        "diagnostic_survived": report["scores"]["survives"],
        "placebo_also": report["scores"]["placebo_also"],
        "wave_end": split(report),
        **audit.p.plan.DENY,
    }


if __name__ == "__main__":
    print(encode(replay()).decode())
