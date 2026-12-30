"""Translate static evidence into a matched, conditional next experiment.

This module accepts the audited outputs of V436, not untrusted scores. A
low instruction count cannot override a missing arithmetic or store proof.
The result is a lab design. There is no launch interface or runtime budget.
"""

from ironmule import tile_flow
from ironmule._experience_store import encode, sha

from . import dream_warp436_study as study
from .dream_match import need

PLAN = "fd007be470642b5bf04b245d6a08ac7bf855cb67efa1a14b414a99514aaca407"
DRAFT = "0fdc13a74b6604591ccfa5845a5c1adc3e5a732f9eeef3411af024ceeece75a3"
TERMS = ("registers", "loop_sites", "shuffle_sites")
CHOICE = ("lxmf0", "lxmf1", "lxmh0", "lxmh1")
WIDTHS = (8, 16)


def screen(images):
    need(set(images) == set(study.ARMS), "missing observation")
    ready = {}
    excluded = {}
    for arm in study.ARMS:
        facts = images[arm]
        costs = study.cost(facts)
        if costs is None:
            excluded[arm] = facts["unresolved"]
            continue
        if arm not in CHOICE:
            excluded[arm] = ["shared_or_scalar_control"]
            continue
        if costs["extra_bank_rounds"]:
            excluded[arm] = ["bank_conflict"]
            continue
        channel = facts["channels"]
        size = 32 if arm[3] == "f" else 16
        need(
            channel["logical_sources"] == 4
            and channel["pair_consumers"] == 8192
            and channel["scalar_components"] == 16384
            and channel["broadcasts"] == costs["shuffle_sites"] == size
            and facts["old_addresses"]["elements"] == 6912
            and facts["other_addresses"]["elements"] == 20736
            and facts["other_addresses"]["columns"] == "bounded_reverse"
            and facts["other_addresses"]["model"] == "sm86_guarded_swiglu"
            and facts["numerical_device_result"] is None
            and costs["matrix_loads"] == 8
            and costs["shared_waves"] == 530
            and facts["sum_order"] == list(range(8)),
            "incomplete parent proof",
        )
        ready[arm] = [costs[k] for k in TERMS]
    selected = min(ready, key=lambda k: (ready[k], k), default=None)
    return {
        "terms": list(TERMS),
        "eligible": ready,
        "excluded": excluded,
        "for_followup_only": selected,
        "service_choice": None,
        "performance_prediction": None,
    }


def _variant(width, layout, state):
    return (
        "j"
        + str(width)
        + ("p" if layout == 36 else "x")
        + str(tile_flow.STATES.index(state))
    )


def experiments(plans):
    arms = {}
    comparisons = []
    for width in WIDTHS:
        cases = plans[str(width)]["controlled_states"]
        for cell in cases:
            layout = cell["physical"]
            timeline = cell["plan"]
            s = timeline["state"]
            if width == 16 and s not in ("direct", "merged"):
                continue
            name = _variant(width, layout["pitch"], s)
            need(name not in arms, "duplicate experiment")
            arms[name] = {
                "width": width,
                "pitch": layout["pitch"],
                "mask": layout["mask"],
                "state": s,
                "slots": layout["slots"],
                "allocation": timeline["allocation_bytes"],
                "program": sha(encode(timeline["timeline"]["steps"])),
                "expected_waits": timeline["timeline"]["waits"],
                "expected_collectives": timeline["timeline"]["barriers"],
                "max_prefetched_steps": timeline["timeline"]["potential_overlap"],
                "expected_mma": width,
                "expected_x_vectors": 1024,
                "expected_y_vectors": 18 * width,
                "width_scope": "original" if width == 8 else "descriptor_2384",
                "actual_ns": None,
            }
        for pitch in (36, 32):
            if width == 8:
                names = [_variant(width, pitch, x) for x in tile_flow.STATES]
                for i, role in enumerate(
                    ("footprint", "rotation", "copy_order", "reader_retirement")
                ):
                    comparisons.append([role, names[i], names[i + 1]])
            else:
                comparisons.append(
                    [
                        "combined_timeline",
                        _variant(16, pitch, "direct"),
                        _variant(16, pitch, "merged"),
                    ]
                )
        for state in tile_flow.STATES if width == 8 else ("direct", "merged"):
            comparisons.append(
                [
                    "pitch_and_allocation",
                    _variant(width, 36, state),
                    _variant(width, 32, state),
                ]
            )
    need(
        len(arms) == 14
        and len(comparisons) == 17
        and all(a != b and a in arms and b in arms for _, a, b in comparisons),
        "incomplete ablation",
    )
    return arms, comparisons


def audit_widths():
    return {str(k): tile_flow.verify_width(k) for k in WIDTHS}


def next_study(raw, attestation):
    need(
        sha(raw["decision438.md"]) == PLAN and sha(raw["future438.md"]) == DRAFT,
        "unbound plan",
    )
    analysis = attestation["analysis"]
    need(
        attestation["device_execution"] is False
        and not attestation["launch_authorized"]
        and not analysis["adopt"]
        and not attestation["g2"]
        and not analysis["training_labels"],
        "foreign outcome",
    )
    selection = screen(analysis["images"])
    panels = audit_widths()
    arms, comparisons = experiments(panels)
    if selection["for_followup_only"] is None:
        arms, comparisons = {}, []
    return {
        "schema": "ironmule.tile-design/1",
        "protocol": PLAN,
        "parent": sha(encode(attestation)),
        "selection": selection,
        "panels": panels,
        "isolated_candidates": arms,
        "contrasts": comparisons,
        "compiled": False,
        "elapsed_ns": None,
        "device_execution": False,
        "activation_allowed": False,
        "launch_authorized": False,
        "g2": False,
        "training_labels": 0,
        "usd": 0,
    }
