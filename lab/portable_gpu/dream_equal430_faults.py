"""Falsify the transfer reader beyond transport digests, before selection."""

from copy import deepcopy

from ironmule._experience_store import encode, sha

from . import dream_equal430_bridge as bridge
from .dream_match import need

trial = bridge.trial
audit = bridge.audit
same = audit.same


def _change(record, path, value):
    item = record
    for part in path[:-1]:
        item = item[part]
    before = item[path[-1]]
    item[path[-1]] = value(before)
    need(encode(item[path[-1]]) != encode(before), "empty mutation")


def increase(x):
    return x + 1


def replace_digest(x):
    return sha(x.encode())


def challenges():
    wave = ("trial", "wave")
    head = ("extra", 0, 0)
    ledger = ("trial", "dense", 0, "ledger")
    return [
        (2, 1, "token_hash", wave + ("tokens",), replace_digest),
        (2, 1, "logits_hash", wave + ("logits",), replace_digest),
        (2, 1, "event_hash", wave + ("events",), replace_digest),
        (2, 1, "permuted_delivery", wave + ("first",), lambda x: x[::-1]),
        (2, 1, "bad_slot", wave + ("calls", 0, "slots", 0), increase),
        (2, 1, "extra_prefill", wave + ("calls",), lambda x: [x[0], *x]),
        (2, 1, "absent_second_prefill", ("extra",), lambda x: x[:1]),
        (2, 1, "duplicate_receipt", ("extra",), lambda x: [x[0], x[0]]),
        (2, 1, "sham_as_bundle", head + (0,), lambda _: 9),
        (2, 2, "bundle_as_sham", head + (0,), lambda _: 1),
        (2, 1, "unearned_tiles", ledger + (0, 8), lambda x: x - 1024),
        (2, 1, "missing_columns", ledger + (4, 7), lambda x: x - 1),
        (2, 1, "unclosed_restore", head + (7,), lambda _: 0),
        (2, 1, "unrecorded_output", ledger + (4, 11), lambda _: 1),
        (2, 1, "late_worker", ledger + (4, 3), lambda _: 2**63 - 1),
        (2, 1, "worker_cpu", ledger + (0, 5), lambda _: 2**63 - 1),
        (2, 1, "ledger_alias", ("trial", "dense", 0, "ledger"), lambda x: x[:4] * 2),
        (2, 1, "bias_in_first_operator", head + (8,), replace_digest),
        (2, 1, "false_hit", head + (4,), lambda x: x - 1),
        (2, 1, "comparison_count", head + (5,), increase),
        (2, 1, "restore_count", head + (6,), increase),
        (2, 1, "switched_reference", ("trial", "arm"), lambda _: "both"),
        (2, 1, "outside_window", ("span", 1), lambda _: 1),
        (7, 1, "invented_reuse", head + (3,), lambda _: 1),
        (7, 1, "fake_saving", ledger + (0, 8), lambda x: x - 1024),
    ]


def _negatives(panel, origins):
    seen = {}
    for i, slot, name, path, mod in challenges():
        raw = panel[i][slot]
        mode = ("bundle", "sham")[slot - 1]
        sizes = audit.CASES[i]
        audit.validate(
            raw, sizes, "checked", mode, deepcopy(origins[i]), raw["span"][0] - 1
        )
        record = deepcopy(raw)
        _change(record, path, mod)
        require_different = sha(encode(record))
        need(
            name not in seen and require_different not in seen.values(),
            "repeated fault",
        )
        try:
            audit.validate(
                record, sizes, "checked", mode, deepcopy(origins[i]), raw["span"][0] - 1
            )
        except ValueError:
            seen[name] = require_different
        else:
            raise ValueError(f"unnoticed mutation {name}")
    return seen


def checked(raw, meta):
    origins = {}
    prompts = trial.inputs(raw)
    checked_panels = {}
    for tag, i in trial.sequence(False):
        if tag == "exact":
            break
        name = f"wave428-{tag}-{i}"
        if tag == "checked" and i > 1:
            break
        record = trial.unpack(raw[name + ".z"])
        trial.validate(record, tag, i, origins, prompts, meta[name]["start"]["start"])
        if tag == "checked":
            for panel in record["panels"]:
                checked_panels[panel["case"]] = panel["records"]
    seen = _negatives(checked_panels, origins)
    return {
        "stage": "checked",
        "scope": "rehashed_in_memory_corruptions",
        "original": sha(encode(sorted(checked_panels.items()))),
        "rejected": seen,
        "distinct": len(seen),
        "measurements": 0,
        "votes": 0,
        "activation": False,
    }
