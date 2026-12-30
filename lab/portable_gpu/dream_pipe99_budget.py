"""Post-hoc timing bounds. Preserve all vetoes and exclude speculative device transfer."""

from . import dream_parent_replay as history
from . import dream_pipe99_memory as memory

need = memory.need
LATEST = "c132b32e7b872befaf906cc05dc0605f41f420016be55235a1daca9ec745625f"


def required(candidate, controls, native_ns, prior_ns):
    """Minimum common advance to match every first and terminal clock.

    Assume only the first native call can be shortened, with a one-for-one
    advance of all later clocks. Also try charging zero for the entire
    interval before the call. These are optimistic necessary conditions.
    """
    need(
        len(controls) == 2
        and len(candidate) == 2
        and all(r.keys() == candidate.keys() for r in controls)
        and all(type(t) is int and t > 0 for t in (native_ns, prior_ns)),
        "missing controls or clocks",
    )
    required_ns = 0
    for k in candidate:
        for record in [candidate, *controls]:
            a, b = record[k]
            need(
                type(a) is int and type(b) is int and 0 < a < b,
                "impossible worker duration",
            )
        for i, t in enumerate(candidate[k]):
            need(t > native_ns + prior_ns, "clock before first output")
            required_ns = max(required_ns, t - min(c[k][i] for c in controls))
    residual = max(0, required_ns - prior_ns)
    return {
        "minimum_common_ns": required_ns,
        "prior_ns": prior_ns,
        "first_native_ns": native_ns,
        "if_setup_free_ns": residual,
        "if_setup_free_fraction": residual / native_ns,
        "setup_alone_insufficient": residual > 0,
        "entire_native_insufficient": residual > native_ns,
    }


def audit(folder):
    _, data, review = memory.reconcile(memory.read(folder))
    limits = []
    mixed = []
    for block, metrics in zip(data["held"], review["held"], strict=True):
        case = metrics["case"]
        methods = metrics["methods"]
        references = [methods[c]["jobs"] for c in "AX"]
        for r in block:
            panel, _, k = r["spec"]
            a, b, rows, *_ = r["calls"][0]
            m = methods[k]
            if case == "E" and k in "BC" and m["paired"] and m["retry"]:
                limits.append(
                    {
                        "panel": panel,
                        "arm": k,
                        **required(m["jobs"], references, b - a, a - r["sent"][0]),
                    }
                )
            if case == "M":
                short = memory.plan.group(panel, case)[1].key
                already = m["arrival"]["early"]
                first = r["frames"][short][0][0]
                mixed.append(
                    {
                        "panel": panel,
                        "arm": k,
                        "admitted": already,
                        "first_claim_short": r["claims"][0][0] == short,
                        "first_prompt_rows": rows,
                        "short_wait_from_submit_ns": first - r["joined"][0],
                        "long_native_overlap_ns": max(
                            0, min(first, b) - max(a, r["joined"][0])
                        )
                        if rows == 55
                        else 0,
                    }
                )
    study = next(d for d in history.load() if d["observation"] == LATEST)
    bad = next(r for r in study["rounds"][0]["pairs"]["B"] if r["wave"] == 14)
    need(
        bad["prefill_delta"] == [0, 0, 0] and study["watcher"] == "veto",
        "changed baseline",
    )
    return {
        "study": memory.PINS["experiment.json"],
        "historical": history.DIGEST,
        "bounds": limits,
        "mixed": mixed,
        "posthoc": True,
        "causal_proof": False,
        "a6000_inbox_known": False,
        "gpu_runs": 0,
        **memory.p.plan.DENY,
    }
