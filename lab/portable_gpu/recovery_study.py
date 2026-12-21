"""Reopen a pinned, rejected mixed study before starting a new local search.

The archived champion, binary and timings are never used as local controls.
A search can reuse bounded suggestions only. Serve and rollback still use the
current machine's verified generation journal.
"""
from __future__ import annotations

import json
import os
import time
from dataclasses import dataclass
from pathlib import Path

from ironmule import experience, load_memory, wave_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle, load_advice, odd_feedback, packet_history, paired_watch

# The first version counted complete groups at the later reader poll.
# Keep its journal intact and never use it to address a v2 rollback.
KIND = "cuda.mixed.recovery.v2"
_INHERIT = ("load_advice", "stagger_dispatch", "stagger_prefix", "stagger_feedback", "partial_dispatch",
            "partial_advice", "tail_dispatch", "tail_advice", "early_dispatch")
_CONFLICTS = ("BURST_COUNTERPROBE", "LOAD_ADVICE", "STAGGER_PREFIX", "STAGGER_FEEDBACK", "JOIN_ADVICE",
              "PARTIAL_ADVICE", "TAIL_ADVICE", "EARLY_DISPATCH", "ODD_DISPATCH", "NARROW_ADVICE", "PACKET_ADVICE",
              "MOE_LATE_PAIR", "LATE_PAIR_ADVICE", "LATE_PAIR_DISPATCH", "PACKET_DISPATCH", "MOE_PACKET")


def _require(ok):
    if not ok:
        raise ValueError("unbound prior study")


def _pinned(path, digest, limit=generation_bundle._MAX_FILE):
    data = generation_bundle._read(path, limit)
    _require(sha(data) == digest)
    return data


def _receipt(path, digest):
    study = json.loads(_pinned(path, digest), object_pairs_hook=paired_watch._unique_pairs)
    pins = study["transfers"]
    _require(set(pins) == {*load_advice._BUNDLES, "audit.json"})
    audit = json.loads(_pinned(path.parent / "audit.json", pins["audit.json"]),
                       object_pairs_hook=paired_watch._unique_pairs)
    progress = audit["restart"]["progress"]
    retry = progress["retry_at_ns"]
    _require(type(retry) is int and retry > 0 and progress["blocked"] is True
             and progress["state"] == "cooldown" and type(progress["distinct_vetoes"]) is int
             and progress["distinct_vetoes"] == 3)
    return study, retry


@dataclass(frozen=True)
class _Review:
    path: Path
    digest: str
    store: Path
    record: str
    encoded: bytes
    sidecars: tuple
    earlier: tuple | None
    dependencies: tuple


def _sidecars(folder):
    return tuple((name, sha(generation_bundle._read(folder / name))) for name in ("mixed.json", "timelines.json")
                 if (folder / name).exists() or (folder / name).is_symlink())


def _review(path, digest, store, memory, study, retry, earlier):
    sidecars = _sidecars(path.parent)
    advice = odd_feedback.derive(path, digest, store)
    if advice is None:
        raise ValueError("no repeatable exclusion in prior study")
    packet = packet_history._proposal(path, digest, advice)
    settings = {key: study["scope"]["runtime"][key] for key in _INHERIT}
    if packet is not None:
        settings.update(packet_dispatch=wave_policy.PACKET, packet_advice=packet)
    else:
        # An output veto does not prove a pairing bottleneck. Give the
        # released probes to the two/four-client comparison alone.
        settings.update(narrow_advice=advice)
    wave_policy.check_packet_advice(settings)
    rows = [e for e in memory.entries(kind=odd_feedback.KIND) if e["scope"]["source"] == digest]
    _require(len(rows) == 1 and not rows[0]["imported"]
             and encode(rows[0]["payload"]) == encode({"advice": advice, "serving_authorized": False}))
    deps = [rows[0]["id"]]
    if earlier is not None:
        from . import late_pair_history

        old_path, old_digest, _ = earlier
        four = late_pair_history._proposal(old_path, old_digest, path, digest, store, advice, report=True)
        if four is None:
            raise ValueError("no repeatable four-way review in both studies")
        if "observations" in four:
            settings["late_pair_abstention"] = four
        else:
            settings.update(late_pair_dispatch=wave_policy.LATE_PAIR, late_pair_advice=four)
        wave_policy.check_late_pair_advice(settings)
        proof = [e for e in memory.entries(kind=late_pair_history.KIND, scope=rows[0]["scope"])
                 if encode(e["payload"]) == encode({"advice": four, "serving_authorized": False})]
        _require(four["source"] == old_digest and len(proof) == 1 and not proof[0]["imported"]
                 and len(proof[0]["dependencies"]) == 2 and proof[0]["dependencies"][1] == deps[0])
        deps.append(proof[0]["id"])
    payload = {"settings": settings, "retry_at_ns": retry, "serving_authorized": False}
    record = memory.append(KIND, rows[0]["scope"], payload, dependencies=deps)
    return _Review(path, digest, store, record, encode(payload), sidecars, earlier, tuple(deps))


def _earlier(args, digest, retry):
    source, checksum = getattr(args, "four_study", None), getattr(args, "four_sha256", None)
    if source is None and checksum is None:
        return None
    _require(source is not None and type(checksum) is str and DIGEST.fullmatch(checksum) and checksum != digest)
    path = Path(source).absolute()
    previous, deadline = _receipt(path, checksum)
    _require(deadline < retry)
    sidecars = _sidecars(path.parent)
    _require(sidecars)
    for name in load_advice._BUNDLES:
        _pinned(path.parent / name, previous["transfers"][name], generation_bundle._MAX_TOTAL)
    return path, checksum, sidecars


def _withdrawal_settings(args, base, memory):
    """Reconstruct only the namespace to withdraw from, without the historical ZIPs.

    The local champion store still verifies the full current hardware, code,
    decision history and revision before a rollback can be committed.
    """
    digest, earlier = args.prior_sha256, getattr(args, "four_sha256", None)
    _require(args.action == "rollback" and base["hardware"]["cc"] == "8.6"
             and getattr(args, "four_study", None) is None
             and (earlier is None or type(earlier) is str and DIGEST.fullmatch(earlier) and digest != earlier))
    memory.verify()
    entries = {row["id"]: row for row in memory.entries() if not row["imported"]}
    matches = []
    for row in entries.values():
        if row["kind"] != KIND or row["scope"]["source"] != digest or row["scope"]["task"] != load_memory._task(base):
            continue
        payload = row["payload"]
        settings = payload["settings"]
        late = settings.get("late_pair_advice", settings.get("late_pair_abstention", {}))
        if late.get("source") != earlier:
            continue
        keys = set(_INHERIT)
        keys.update(("packet_dispatch", "packet_advice") if "packet_dispatch" in settings else ("narrow_advice",))
        if earlier is not None:
            if "late_pair_abstention" in settings:
                keys.add("late_pair_abstention")
            else:
                keys.update(("late_pair_dispatch", "late_pair_advice"))
        deps = row["dependencies"]
        _require(set(settings) == keys and payload["serving_authorized"] is False
                 and len(deps) == 1 + int(earlier is not None) and all(key in entries for key in deps))
        wave_policy.check_packet_advice(settings)
        hint = settings.get("packet_advice", settings.get("narrow_advice"))
        odd = entries[deps[0]]
        expected = {key: hint[key] for key in ("source", "failed", "attempts", "split")}
        _require(hint["source"] == digest and odd["kind"] == odd_feedback.KIND and odd["scope"] == row["scope"]
                 and encode(odd["payload"]) == encode({"advice": expected, "serving_authorized": False}))
        if earlier is not None:
            from . import late_pair_history

            proof = entries[deps[1]]
            _require(proof["kind"] == late_pair_history.KIND and proof["scope"] == row["scope"]
                     and len(proof["dependencies"]) == 2 and proof["dependencies"][1] == deps[0]
                     and proof["dependencies"][0] in entries
                     and entries[proof["dependencies"][0]]["scope"]["source"] == earlier
                     and encode(proof["payload"]) == encode({"advice": late, "serving_authorized": False}))
        matches.append(settings)
    _require(len(matches) == 1)
    return matches[0]


def bind(args, base):
    """Derive once per process, verify the inputs and journal again on every binding."""
    digest = getattr(args, "prior_sha256", None)
    if (type(digest) is not str or not DIGEST.fullmatch(digest)
            or any("IRONMULE_" + name in os.environ for name in _CONFLICTS)):
        raise ValueError("provide a pinned prior study without manual search overrides")
    root = Path(args.state).absolute() / "review"
    memory = experience.Memory(root / "load-advice")
    if getattr(args, "prior_study", None) is None:
        _require(getattr(args, "action", None) == "rollback")
        base["runtime"].update(_withdrawal_settings(args, base, memory))
        wave_policy.stagger_enabled(base, None)
        return
    path = Path(args.prior_study).absolute()
    study, retry = _receipt(path, digest)
    earlier = _earlier(args, digest, retry)
    _require(base["hardware"]["cc"] == "8.6" and all(encode(study["scope"][key]) == encode(base[key])
             for key in ("model", "gguf_sha256", "workloads")))
    review = getattr(args, "_study_review", None)
    if review is None:
        review = _review(path, digest, root, memory, study, retry, earlier)
        args._study_review = review
    _require(isinstance(review, _Review) and (path, digest, root) == (review.path, review.digest, review.store)
             and review.sidecars and _sidecars(path.parent) == review.sidecars and review.earlier == earlier)
    for name in load_advice._BUNDLES:
        _pinned(path.parent / name, study["transfers"][name], generation_bundle._MAX_TOTAL)
    memory.verify()
    entries = [e for e in memory.entries(kind=KIND) if e["id"] == review.record]
    _require(len(entries) == 1 and not entries[0]["imported"] and entries[0]["dependencies"] == list(review.dependencies)
             and encode(entries[0]["payload"]) == review.encoded and entries[0]["scope"]["source"] == digest
             and entries[0]["scope"]["task"] == load_memory._task(base))
    payload = entries[0]["payload"]
    _require(payload["serving_authorized"] is False and payload["retry_at_ns"] == retry)
    if getattr(args, "action", None) == "learn" and time.time_ns() < retry:
        raise ValueError(f"prior search in cooldown until {retry} ns")
    base["runtime"].update(payload["settings"])
    wave_policy.stagger_enabled(base, None)


def routes(args, base, parent):
    """Only physical labels may cross into the first layout trial after a local G1.

    The historical vetoes have already been replayed by bind. Reopen the
    same bounded bundles and require all three searches to agree on their
    routing input. The local search must select and qualify its own layout.
    """
    from ironmule import layout_policy

    from . import layout_oracle

    review = getattr(args, "_study_review", None)
    _require(isinstance(review, _Review) and args.action == "learn" and type(parent) is str
             and DIGEST.fullmatch(parent) and base["hardware"]["cc"] == "8.6")
    current = {**base, "runtime": dict(base["runtime"])}
    for key in (*_INHERIT, "late_pair_advice", "late_pair_dispatch", "late_pair_abstention",
                "packet_dispatch", "packet_advice", "narrow_advice"):
        current["runtime"].pop(key, None)
    bind(args, current)
    _require(encode(current) == encode(base))
    study, _ = _receipt(review.path, review.digest)
    previous, labels = {}, None
    for i, (name, trial) in enumerate(zip(load_advice._BUNDLES, study["trials"], strict=True)):
        archive = load_advice._receipt(review.path.parent / name, study["transfers"][name], previous, trial)
        if not i:
            _require(encode(archive["scope"]) == encode(study["scope"]))
            continue
        data = archive["screen"]["routes"]
        _require(trial["status"] == "veto" and encode(archive["champion"]) == encode(study["scope"])
                 and sha(encode(data)) == trial["strategy"]["layout"]["routing"]
                 and (labels is None or encode(labels) == encode(data)))
        labels = data
    layout_policy.validate_routes(labels)
    layout_oracle.cases(labels)
    selected = layout_policy.select(labels, parent)
    _require(selected["parent"] == parent and selected["routing"] == sha(encode(labels)))
    return labels
