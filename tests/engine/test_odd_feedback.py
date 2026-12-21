"""Synthetic controls for negative learning. No fixture qualifies a worker."""
from copy import deepcopy
from io import BytesIO
from zipfile import ZipFile

import pytest
from test_load_memory import extract, study  # noqa: F401
from test_odd_policy import _search
from test_paired_watch import archive  # noqa: F401

from ironmule import evolution, experience, load_memory
from ironmule._experience_store import encode, sha
from lab.portable_gpu import odd_feedback as feedback


@pytest.fixture(scope="module")
def panel():
    parent, history, screen, plan = _search("greedy")
    for i, row in enumerate(screen["rows"]):
        mixed = row["sample"]["mixed"]
        mixed["stagger"]["elapsed"] += i / 1000
        if "odd_triple" in row["plan"]:
            mixed["greedy"] = False
    evolution.validate_screen(screen, plan, parent, history=history)
    confirmation = deepcopy(next(r["sample"] for r in screen["rows"] if r["plan"] == plan))
    confirmation["mixed"]["stagger"]["elapsed"] += 1
    return {"scope": dict(parent, strategy=plan), "screen": screen, "confirmation": confirmation}


def _odd(data):
    return [r for r in data["screen"]["rows"] if "odd_triple" in r["plan"]]


def test_two_packs_twice_per_screen_and_no_reuse_across_attempts(panel):
    seen = set()
    assert feedback._screen(panel, seen)[1] == 4
    assert len(seen) == len(panel["screen"]["rows"]) + 1
    with pytest.raises(ValueError):
        feedback._screen(deepcopy(panel), seen)


def test_three_attempts_need_the_same_unchanged_fingerprints(panel):
    seen, attempts = set(), []
    for i in range(4):
        data = deepcopy(panel)
        for sample in [data["confirmation"], *(r["sample"] for r in data["screen"]["rows"])]:
            if i == 3:
                sample["mixed"]["split_digests"][1] = "d"*64
            sample["mixed"]["stagger"]["elapsed"] += 2*i
        attempts.append(feedback._screen(data, seen))
    assert feedback._fit(attempts[:2]) is None
    assert feedback._fit(attempts[1:]) is None
    assert feedback._fit([*attempts[:2], None]) is None
    assert feedback._fit(attempts[:3]) == {"split": 7, "failed": 12, "attempts": 3}


@pytest.mark.parametrize("fault", ["tried", "parent", "repeat", "direct", "confirmation", "mapping", "numeric"])
def test_summary_cannot_replace_or_relabel_search_evidence(panel, fault):
    data = deepcopy(panel)
    plan, screen = data["scope"]["strategy"], data["screen"]
    data["mmvq_test"] = {"arms": ["synthetic"]}
    parent = plan["layout"]["parent"]
    direct = {"deferrals": [], "confirmation": deepcopy(data["confirmation"]["mixed"]["stagger"])}
    for k, target in (("controls", screen["baseline"]), ("nominated", plan)):
        direct[k] = [deepcopy(r["sample"]["mixed"]["stagger"]) for r in screen["rows"] if r["plan"] == target]
    summary = {"strategy": plan, "selection": "adaptive_search", "probes": 30, "unique_direct_candidates": 14,
               "mapped_probe_counts": [2]*14, "direct_stagger": direct, "numeric_arms": ["synthetic"]}
    tried = []
    feedback._attempt(data, summary, parent, tried)
    if fault == "tried":
        screen["tried"].append(screen["baseline"])
    elif fault == "parent":
        parent = "0"*64
    elif fault == "repeat":
        screen["tried"] = tried = [deepcopy(plan)]
    elif fault == "direct":
        direct["controls"][0]["elapsed"] += 1
    elif fault == "confirmation":
        direct["confirmation"]["digest"] = "0"*64
    elif fault == "mapping":
        summary["mapped_probe_counts"].pop()
    else:
        summary["numeric_arms"].append("different")
    with pytest.raises(ValueError):
        feedback._attempt(data, summary, parent, tried)


@pytest.mark.parametrize("fault", ["pass", "regular", "compact", "mixed", "first", "second", "stagger",
                                   "control", "anchor", "confirmation", "nominated", "missing pack"])
def test_any_other_output_change_or_conflicting_comparison_abstains(panel, fault):
    data = deepcopy(panel)
    row = _odd(data)[-1]
    sample = row["sample"]
    mixed = sample["mixed"]
    rows = data["screen"]["rows"]
    if fault == "pass":
        mixed["greedy"] = True
    elif fault == "regular":
        sample["digest"] = "0"*64
    elif fault == "compact":
        sample["compact"] -= 1
    elif fault == "mixed":
        mixed["digest"] = "0"*64
    elif fault in ("first", "second"):
        mixed["split_digests"][int(fault == "second")] = "0"*64
    elif fault == "stagger":
        mixed["stagger"]["digest"] = "0"*64
    elif fault == "control":
        rows[0]["sample"]["mixed"]["greedy"] = False
    elif fault == "anchor":
        anchor = {k: v for k, v in row["plan"].items() if k != "odd_triple"}
        next(r for r in rows if r["plan"] == anchor)["sample"]["mixed"]["greedy"] = False
    elif fault == "confirmation":
        data["confirmation"]["mixed"]["greedy"] = False
    elif fault == "nominated":
        data["scope"]["strategy"] = row["plan"]
    else:
        rows[:] = [r for r in rows if r["plan"] != row["plan"]]
    assert feedback._screen(data, set()) is None


@pytest.mark.parametrize("fault", ["copy", "missing", "no anchor", "prefix", "marker", "calls",
                                   "fixed calls", "odd step", "not selective", "fallback", "greedy int"])
def test_assigned_knob_alone_is_not_measured_exposure(panel, fault):
    data = deepcopy(panel)
    row, second = _odd(data)[:2]
    sample = row["sample"]
    mixed = sample["mixed"]
    rows = data["screen"]["rows"]
    if fault == "copy":
        second["sample"] = deepcopy(sample)
    elif fault == "missing":
        rows.remove(row)
    elif fault == "no anchor":
        anchor = {k: v for k, v in row["plan"].items() if k != "odd_triple"}
        rows[:] = [r for r in rows if r["plan"] != anchor]
    elif fault == "prefix":
        mixed["stagger"]["split"] = 6
    elif fault == "marker":
        mixed["odd_triples"] = [0, True]
    elif fault == "calls":
        sample["execution"]["short_calls"][-1] = 390
    elif fault == "fixed calls":
        mixed["short_calls"][-1] = 468
    elif fault == "odd step":
        mixed["stagger"]["odd_triples"] = 0
    elif fault == "not selective":
        mixed["triples"] = 4
    elif fault == "fallback":
        sample["fallback"] += 1
    else:
        mixed["greedy"] = 0
    with pytest.raises(ValueError):
        feedback._screen(data, set())


def _rollback(folder, template, fault=None):
    """Use separate native images to distinguish G1 and its original."""
    scope = dict(template["scope"], shape=[256, 64])
    origin = dict.fromkeys(scope["binary"], "e"*64)
    control, champion = (deepcopy(arm["before"]) for arm in template["rounds"][0]["arms"][:2])
    control["native"] = dict.fromkeys(control["native"], "e"*64)
    champion["compact"] = champion["requests"]["completed"] = 2
    trials = [{"event": str(i)*64} for i in range(1, 5)]
    names = [f"{i}/archive.json" for i in range(1, 5)]
    raw = BytesIO()
    status = {"revision": 0, "generation": 0, "active": None, "event": None}
    with ZipFile(raw, "w") as bundle:
        for i, trial in enumerate(trials, 1):
            if fault == "chain" and i == 3:
                status["active"] = trials[1]["event"]
            bundle.writestr(f"{i}/before.json", encode(status))
            status = dict(trial, active=trials[0]["event"], revision=i, generation=1,
                          champion_shape=scope["shape"], origin_binary=origin)
            bundle.writestr(f"{i}/after.json", encode(status))
        bundle.writestr("status.json", encode(status))
    after = {"revision": 5, "generation": 0, "active": None, "event": "5"*64}
    worker = {"failure": "injected managed session exception", "after": after, "champion": champion,
              "restored": control, "stale_restore": "blocked"}
    audit = {"trials": 4, "restart": status, "original_unchanged": True, "changed_device_digest": "isolated",
             "missing_revision": "blocked", "damaged_artifacts": 1, "worker": worker}
    if fault == "unbound":
        status["event"] = trials[-2]["event"]
    elif fault == "restored G1":
        control["native"] = champion["native"]
    elif fault == "stale":
        worker["stale_restore"] = "allowed"
    elif fault == "generation":
        after["generation"] = 1
    elif fault == "champion":
        champion["compact"] = 0
    elif fault == "device":
        audit["changed_device_digest"] = "shared"
    receipts = {"audit.json": encode(audit), "last.zip": raw.getvalue()}
    for name, body in receipts.items():
        (folder / name).write_bytes(body)
    pins = {k: sha(v) for k, v in receipts.items()}
    if fault in pins:
        pins[fault] = "0"*64
    report = {"scope": scope, "trials": trials, "transfers": pins,
              "records": [{"origin_binary_sha256": sha(encode(origin))}]}
    feedback._recovery(folder, report, names, origin)


def test_restored_worker_checks_identity_and_rollback(tmp_path, archive):  # noqa: F811
    _rollback(tmp_path, archive)


@pytest.mark.parametrize("fault", ["chain", "unbound", "stale", "generation", "champion", "restored G1",
                                   "device", "last.zip", "audit.json"])
def test_broken_retention_cannot_supply_feedback(tmp_path, archive, fault):  # noqa: F811
    with pytest.raises(ValueError):
        _rollback(tmp_path, archive, fault)


def test_local_memory_is_bound_idempotent_and_never_a_substitute_for_receipts(tmp_path, study):  # noqa: F811
    profile = extract(study)
    path, store = tmp_path / "measurement.json", tmp_path / "private"
    path.write_bytes(encode(study))
    digest = sha(path.read_bytes())
    advice = {"source": digest, "failed": 12, "attempts": 3, "split": 7}
    for change in ({"source": "e"*64}, {"attempts": 2}, {"failed": 11}, {"serving_authorized": True}):
        with pytest.raises(ValueError):
            feedback._remember(store, profile, dict(advice, **change))
    assert not store.exists()
    for _ in range(2):
        assert feedback._remember(store, profile, advice) == advice
    source, result = experience.Memory(store / "load-advice").entries()
    assert result["kind"] == feedback.KIND and result["dependencies"] == [source["id"]]
    assert result["scope"] == source["scope"] == profile["binding"]
    assert load_memory.restore(store, source["id"]) == profile
    assert result["payload"] == {"advice": advice, "serving_authorized": False}
    # Reopening an older study with no odd dispatch cannot return a stored lesson.
    assert feedback.derive(path, digest, store) is None
    with pytest.raises(ValueError):
        feedback.derive(path, "a"*64, store)
    study["scope"]["runtime"]["odd_dispatch"] = "odd-triple-v1"
    study["scope"]["runtime"]["stagger_prefix"] = 7
    study["trials"].pop()
    path.write_bytes(encode(study))
    assert feedback.derive(path, sha(path.read_bytes()), store) is None
