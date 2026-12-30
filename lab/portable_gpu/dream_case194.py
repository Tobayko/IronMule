"""Nonuniform synthetic clocks and known counts. Never recorded device traffic."""

from ironmule._experience_store import encode, sha

from . import dream_framing194 as frame
from . import dream_sim183 as sim
from .dream_match import need

reader = frame.reader
SHAPES = (("44117-mixed16", 5, 110, 8), ("44021-copy2", 0, 298, 16))


def assignment(n, width):
    cases = []
    truth = []
    for layer in range(39):
        experts = 8 + 6 * layer
        q, rem = divmod(8 * n, experts)
        up = bytes((17 * layer + (k % experts)) % 256 for k in range(8 * n))
        cases.append((up, up))
        active = rem * ((q + width) // width) + (experts - rem) * (
            (q + width - 1) // width
        )
        truth.append(
            {
                "active": active,
                "experts": experts,
                "pairs": experts * q * (q - 1) // 2 + rem * q,
                "peak": q + int(rem > 0),
                "unused_columns": active * width - 8 * n,
            }
        )
    return cases, truth


def fixture(profile, reference, shape):
    label, index, n, width = shape
    ref = reader.cov.routes._reference(reference)["waves"][label]
    inputs = [
        sha(encode(["fixture193", label, i])) for i in range(len(ref["full_shapes"]))
    ]
    scope = frame.Scope(
        sha(encode(["simulation", label, index])),
        sha(b"simulated gpu"),
        sha(b"simulated build"),
        (0, 1, 7, 11, 7),
    )
    anchor = scope.anchor(label, index, inputs, reference)
    binding = reader.edges.bias.device.evidence.fingerprints(anchor, label, ref, inputs)
    _, templates = reader.cov.inventory(profile, reference)
    marker = ref["full_shapes"][index]
    need(marker["prompt"] == n and ref["width"] == width, "unexpected synthetic shape")
    template = templates[reader.cov.shape_key(marker)]
    cases, truth = assignment(n, width)
    frames = []
    predictions = []
    for step, role in enumerate(reader.steps):
        key = reader.dual.ticket(sha(encode([binding, step, role])), label, index, ref)
        armed = role == "B"
        packet = sim.fixtures.packet(cases, n, width, key)[1] if armed else b""
        raw = sim.generate(template, n, width, key, armed)
        raw[0].update(pid=11, tid=7)
        # Build the reference from the generator's ordered stream. The reader
        # must reconstruct it from device clocks and correlations alone.
        controls = {8: [], 1: []}
        branches = {"q4": [], "q5": []}
        observed = []
        values = []
        kernels = raw[2::2]
        for j, event in enumerate(kernels):
            event["dur"] = 2 + (step + 3 * j + j // 7) % 6
            duration = 1000 * event["dur"]
            values.append(duration)
            name = event["name"]
            if name.startswith("void im181_snapshot<"):
                observed.append(duration)
            elif name.startswith("void mul_mat_q<(ggml_type)8,"):
                padding = kernels[j - 1]["args"]["grid"][1]
                if padding in controls:
                    controls[padding].append(j)
            else:
                for kind, dtype in (("q4", 12), ("q5", 13)):
                    if name.startswith(f"void mul_mat_q<(ggml_type){dtype},"):
                        branches[kind].append(values[-3:])
        pre = [values[j - 1 : j + 2] for j in controls[8]]
        post = [values[j - 1 : j + 2] for j in controls[1]]
        clock = {
            "roles": {**branches, "pre": pre[:-1], "post": post},
            "suffix": pre[-1],
            "observer_ns": sum(observed),
            "gap_ns": raw[0]["dur"] * 1000 - sum(values),
        }
        predictions.append((clock, observed, truth if armed else []))
        # Deliberately export in reverse event order, including the marker.
        data = encode({"traceEvents": raw[::-1]})
        start = 1000000000 + step * 40000000
        wall = (
            start,
            start + 1000,
            start + 31000000 + step * 100,
            start + 32000000 + step * 100,
        )
        frames.append(frame.Pass(role, wall, data, packet))
    return (scope, label, index, inputs, tuple(frames)), predictions


def seal(args, reference):
    scope, label, index, inputs, frames = args
    tip = scope.anchor(label, index, inputs, reference)
    for i, rec in enumerate(frames):
        tip = rec.commit(tip, i)
    return tip


def run(profile, reference, shape):
    args, oracle = fixture(profile, reference, shape)
    result = frame.verify(profile, reference, *args, seal(args, reference))
    for (prediction, shots, costs), row in zip(oracle, result["passes"], strict=True):
        need(
            row["costs"] == costs
            and row["snapshot_ns"] == shots
            and all(row["clock"][k] == v for k, v in prediction.items()),
            "wrong join",
        )
    need(
        [r["wall_delta_ns"] for r in result["comparison"]] == [100, -100, -100, -200],
        "order comparison",
    )
    return {
        "simulation": True,
        "marker": list(shape),
        "schedule": list(reader.steps),
        "sealed": result["sealed"],
        "digest": sha(encode(result)),
        "stages_checked": 39 * 6 * 4 * 3,
        "observations": 78,
        "observer_ns": [v[0]["observer_ns"] for v in oracle],
        "event_loss_excluded": False,
        "serving": False,
        "device_execution": False,
    }


def faults(profile, reference):
    """Distinguish a stale receipt, a replay, a plausible swap and a forged origin."""
    from dataclasses import replace

    import numpy as np

    args, _ = fixture(profile, reference, SHAPES[0])
    *config, frames = args
    tip = seal(args, reference)
    outcomes = {}

    def reject(name, records, reason, original=False):
        changed = (*config, tuple(records))
        digest = tip if original else seal(changed, reference)
        try:
            frame.verify(profile, reference, *changed, digest)
        except ValueError as exc:
            need(
                str(exc) == f"unverified CPU experiment ({reason})",
                "unexpected rejection " + str(exc),
            )
            outcomes[name] = reason
        else:
            raise ValueError("missed " + name)

    changed = list(frames)
    changed[1] = replace(frames[1], raw=frames[1].raw + b" ")
    reject("changed_bytes", changed, "different supervisor commitment", True)
    changed[1] = replace(frames[3], wall=frames[1].wall)
    reject("reuse_other_order", changed, "marker identity")
    for j in (1, 3):
        data = np.frombuffer(frames[j].packet, "<i4").reshape(78, -1).copy()
        data[:4, 20:] = data[[2, 3, 0, 1], 20:]
        changed[j] = replace(frames[j], packet=data.tobytes())
        if j == 1:
            reject("two_valid_layers_swapped", changed, "unstable witness")
    # Both altered packets and an untrusted replacement commitment agree.
    # This boundary must never be treated as evidence of actual execution.
    altered = (*config, tuple(changed))
    replay = frame.verify(profile, reference, *altered, seal(altered, reference))
    need(
        replay["sealed"] != tip
        and not any(
            replay[k]
            for k in (
                "device_execution_attested",
                "event_loss_excluded",
                "service_qualified",
                "training_labels",
            )
        ),
        "untrusted receipt promoted",
    )
    return {
        "refused": outcomes,
        "replaced_origin_detectable": False,
        "forged_seal": replay["sealed"],
        "simulation": True,
        "execution_proof": False,
        "authorized": False,
    }
