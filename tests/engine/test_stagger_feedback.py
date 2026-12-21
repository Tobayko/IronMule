"""Synthetic screens exercise output attribution under a fixed search history."""
import stat
from copy import deepcopy
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

import pytest
from test_dual_policy import _start
from test_load_memory import _rebind, study  # noqa: F401
from test_stagger_memory import _period
from test_stagger_search import run
from test_wave_policy import PARENT

from ironmule import experience, load_memory
from ironmule._experience_store import encode, sha
from lab.portable_gpu import load_advice, paired_35b, paired_watch
from lab.portable_gpu import stagger_feedback as feedback


@pytest.fixture(scope="module")
def panels():
    """Two distinct failed nominations. Only the added arrival split changes output."""
    runs, tried = [], []
    for _ in range(2):
        champion, history, screen, plan = run("output", tried=tried)
        champion.update(model=paired_watch.MODEL, gguf_sha256=paired_watch.MODEL_SHA256,
                        workloads=[paired_35b.workload_digest(seed) for seed in paired_35b.SEEDS])
        champion["hardware"]["device_sha256"] = "c"*64
        history += [{"status": "veto", "champion": PARENT, "active": PARENT, "strategy": sha(encode(p))}
                    for p in tried]
        fresh = _start(champion, history)
        fresh.update(rows=screen["rows"], tried=list(tried))
        for index, row in enumerate(fresh["rows"]):
            extra = row["sample"]["mixed"]["stagger"]
            extra["elapsed"] += (index + 1) / 1000
            if "cohort" in row["plan"]:
                extra["digest"] = "9"*64
        confirmation = next(r["sample"] for r in fresh["rows"] if r["plan"] == plan)
        runs.append({"champion": champion, "scope": dict(champion, strategy=plan),
                     "screen": fresh, "watch_history": history, "confirmation": deepcopy(confirmation),
                     "rounds": [_period(champion, j, 7) for j in (0, 1)]})
        for index, period in enumerate(runs[-1]["rounds"]):
            for arm in period["arms"]:
                arm["result"].update(passed=True, seed=period["seed"], workload_sha256=champion["workloads"][index])
        tried.append(plan)
    return runs


def _write(root, data, runs):
    scope = data["scope"] = runs[0]["champion"]
    data["records"][1]["parent"] = PARENT
    _rebind(data)
    n = len(runs)+1
    data.update(answers=636*n, trials=data["trials"][:n], raw_recalculation=data["raw_recalculation"][:n],
                attempts=[], reported_winner=PARENT)
    last = data["trials"][-1]
    audit = encode({"trials": n, "restart": {"event": last["event"], "active": PARENT}})
    (root / "audit.json").write_bytes(audit)
    data["transfers"] = {"audit.json": sha(audit)}
    entries = {}
    for i, trial in enumerate(data["trials"]):
        raw = data["raw_recalculation"][i]
        trial.update(active=PARENT, shape=scope["shape"])
        raw["retained"] = PARENT
        if not i:
            raw["decision"] = trial["event"] = PARENT
            archive = {"scope": scope}
        else:
            archive = runs[i-1]
            plan = archive["scope"]["strategy"]
            trial.update(strategy=plan, parent=PARENT)
            data["attempts"].append({"strategy": plan, "probes": len(archive["screen"]["rows"])})
            for order in raw["orders"]:
                candidate = order["arrivals"]["B"]
                for width in ("2", "4", "8", "16", "aggregate"):
                    candidate[width].update(cohort_deferrals=0, cohort_capacity_bound=0)
                    if width.isdigit():
                        candidate[width]["stripe_calls"] = {k: int(int(k) <= int(width)) for k in ("2", "4", "8")}
                for mode, name in (("bin", "moves"), ("cohort", "deferrals")):
                    candidate["quality"].update({mode+"_enabled": False, mode+"_"+name: 0,
                        mode+"_"+name+"_by_wave": [0, 0], mode+"_capacity_bound": 0,
                        mode+"_capacity_bound_by_wave": [0, 0]})
        entries[f"{i+1}/archive.json"] = archive
        entries[f"{i+1}/after.json"] = {"event": trial["event"], "active": PARENT}
        name = load_advice._BUNDLES[i]
        with ZipFile(root / name, "x") as z:
            for path, obj in entries.items():
                info = ZipInfo(path)
                info.external_attr = (stat.S_IFREG | 0o600) << 16
                z.writestr(info, encode(obj), compress_type=ZIP_DEFLATED)
        data["transfers"][name] = sha((root / name).read_bytes())
    path = root / "measurement.json"
    path.write_bytes(encode(data))
    return path, sha(path.read_bytes())


def test_feedback_is_private_and_never_resumes_without_raw_evidence(tmp_path, study, panels):  # noqa: F811
    path, digest = _write(tmp_path, study, panels)
    store = tmp_path / "private"
    for _ in range(2):
        assert feedback.derive(path, digest, store) == {"source": digest, "split": 7, "mismatches": 8}
    memory = experience.Memory(store / "load-advice")
    source, result = memory.entries()
    assert result["kind"] == feedback.KIND and result["dependencies"] == [source["id"]]
    assert source["payload"]["serving_authorized"] is result["payload"]["serving_authorized"] is False
    assert source["kind"] == load_memory.KIND and source["scope"] == result["scope"]
    other = tmp_path / "import"
    foreign = experience.Memory(other / "load-advice")
    foreign.import_file(memory.export(tmp_path / "portable.zip"))
    assert all(row["imported"] for row in foreign.entries())
    with pytest.raises(ValueError):
        feedback.derive(path, "a"*64, store)
    (tmp_path / "retry.zip").write_bytes(b"damaged")
    with pytest.raises(ValueError):
        feedback.derive(path, digest, store)
    with pytest.raises(ValueError):
        feedback.derive(path, digest, other)
    (tmp_path / "retry.zip").unlink()
    with pytest.raises(ValueError):
        feedback.derive(path, digest, store)


def test_one_failed_round_cannot_teach_a_rule(tmp_path, study, panels):  # noqa: F811
    assert feedback.derive(*_write(tmp_path, study, panels[:1]), tmp_path / "state") is None
    assert not (tmp_path / "state").exists()


def _cohorts(archive):
    return [r for r in archive["screen"]["rows"] if "cohort" in r["plan"]]


@pytest.mark.parametrize("fault", ["match", "unstable", "regular", "early", "late", "inactive"])
def test_a_single_contradiction_prevents_any_advice(panels, fault):
    archive = deepcopy(panels[0])
    row = _cohorts(archive)[0]
    sample = row["sample"]
    extra = sample["mixed"]["stagger"]
    if fault == "match":
        extra["digest"] = archive["screen"]["rows"][0]["sample"]["mixed"]["stagger"]["digest"]
    if fault == "unstable":
        extra["digest"] = "8"*64
    if fault == "regular":
        sample["digest"] = "8"*64
    if fault in ("early", "late"):
        sample["mixed"]["split_digests"][int(fault == "late")] = "8"*64
    if fault == "inactive":
        extra.update(deferred=0, pairs=5, short_calls=429)
    assert feedback._screen(archive, archive["scope"]["strategy"], PARENT, [], 7) is None


@pytest.mark.parametrize("fault", ["duplicate", "missing", "packing", "prefix", "spill", "anchor", "parent"])
def test_repeated_observations_cannot_be_substituted(panels, fault):
    archive = deepcopy(panels[0])
    rows = archive["screen"]["rows"]
    first, second = _cohorts(archive)[:2]
    if fault == "duplicate":
        second["sample"] = deepcopy(first["sample"])
    if fault == "missing":
        rows.remove(second)
    if fault == "packing":
        first["plan"]["packed"] ^= 1
    if fault == "prefix":
        first["sample"]["mixed"]["stagger"]["split"] = 6
    if fault == "spill":
        first["sample"]["mixed"]["deferrals"][0] = 1
    if fault == "anchor":
        settings = {k: v for k, v in first["plan"].items() if k != "cohort"}
        anchor = next(r for r in rows if r["plan"] == settings)
        anchor["sample"]["mixed"]["stagger"]["digest"] = "9"*64
    if fault == "parent":
        archive["watch_history"][0]["active"] = "8"*64
    with pytest.raises(ValueError):
        feedback._screen(archive, archive["scope"]["strategy"], PARENT, [], 7)


def test_no_fallback_to_a_prior_study_when_last_screen_contradicts(tmp_path, study, panels):  # noqa: F811
    store = tmp_path / "private"
    path, digest = _write(tmp_path, deepcopy(study), panels)
    assert feedback.derive(path, digest, store)["mismatches"] == 8
    changed = deepcopy(panels)
    last = _cohorts(changed[-1])[-1]
    last["sample"]["mixed"]["stagger"]["digest"] = "3"*64
    later = tmp_path / "later"
    later.mkdir()
    assert feedback.derive(*_write(later, study, changed), store) is None
