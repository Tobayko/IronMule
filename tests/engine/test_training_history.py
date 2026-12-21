"""Offline-only training contracts. All fixtures below are synthetic."""
from copy import deepcopy

import pytest

from ironmule import experience
from ironmule._experience_store import encode, sha
from lab.portable_gpu import local_shape_learning as local
from lab.portable_gpu import repeat_learning as repeat
from lab.portable_gpu import training_history as history
from tests.engine.test_kernel_prior import _study


def _blocks(start):
    def matrix(i, best):
        return [[float((k + 1) * (i + 1) * (0.9 if a == best else 1))
                 for k in range(len(repeat.METRICS))] for a in range(6)]
    return [[matrix(i, 0), matrix(i + 1, 4)] for i in range(start, start + 6, 2)]


def test_reversed_observations_can_change_scores_but_never_the_prediction():
    prior = [_blocks(10), _blocks(20)]
    later = [_blocks(30)]
    original = repeat.compare(prior, later)
    for _, reverse in later[0]:
        reverse.reverse()
    changed = repeat.compare(prior, later)
    assert original["models"] == changed["models"]
    assert original["models"]["pooled"]["blocks"] == 6
    for name in original["scores"]:
        rows = original["scores"][name]["blocks"]
        after = changed["scores"][name]["blocks"]
        assert [x["choice"] for x in rows] == [x["choice"] for x in after]
        assert [x["best"] for x in rows] != [x["best"] for x in after]
    assert original["scores"]["pooled"]["overall"]["best_choices"] == 3
    assert changed["scores"]["pooled"]["overall"]["best_choices"] == 0
    assert changed["offline_comparison_blockers"]
    assert original["performance_evidence"] is original["serving_authorized"] is False


@pytest.mark.parametrize("defect", ["leak", "duplicate", "absent", "metric", "boolean", "infinite", "zero"])
def test_probe_pairs_require_disjoint_complete_positive_observations(defect):
    train, test = [_blocks(0), _blocks(10)], [_blocks(30)]
    if defect == "leak":
        test[0][1][1] = train[0][0][0]
    elif defect == "duplicate":
        test[0][1][1] = test[0][0][1]
    elif defect == "absent":
        train[0].pop()
    elif defect == "metric":
        test[0][0][0][0].pop()
    else:
        test[0][0][0][0][0] = {"boolean": True, "infinite": float("inf"), "zero": 0.}[defect]
    with pytest.raises(ValueError):
        repeat.compare(train, test)


def test_one_width_regression_blocks_even_a_favorable_global_result():
    grids = [_study(10, four=(128, 4)), _study(20, four=(128, 4))]
    local_grid = _study(30, four=(128, 4))[0]
    model = local.fit(grids)
    good = local.suggest(model, local_grid)
    assert good["probe"] == [128, 4]
    assert good["serving_authorized"] is good["performance_evidence"] is False
    next(row for row in local_grid if (row["threads"], row["parts"], row["rows"]) == (128, 4, 4))["us"] = 61
    assert local.suggest(model, local_grid)["probe"] is None
    assert local.suggest(local.fit([_study(10), _study(20)]), _study(30, four=(128, 4))[0])["probe"] is None


def test_transfer_results_do_not_retrain_or_reselect():
    training = [_study(1, four=(128, 4)), _study(11, four=(128, 4))]
    later, extra = [_study(21, four=(128, 4))], [_study(31, four=(128, 4))[:2]]
    before = local.compare(training, later, extra)
    extra[0][1] = _study(41, fast=(256, 64), four=(256, 64))[0]
    after = local.compare(training, later, extra)
    assert before["model"] == after["model"] and before["later"] == after["later"]
    for k, item in before["external"][0].items():
        other = after["external"][0][k]
        assert other["shape"] == item["shape"] and other["ratio_to_incumbent"] > item["ratio_to_incumbent"]
    with pytest.raises(ValueError, match="duplicate"):
        local.compare(training, later, [training[0][:2]])


@pytest.mark.parametrize("fault", ["device", "duplicate", "chronology", "missing", "coverage"])
def test_experiment_split_prevents_shared_hosts_and_mixed_periods(fault):
    rows = [[i, list(range(i*4+1, i*4+5)), [], [0]*3 if i >= 4 else []] for i in range(11)]
    grids, probes = history._split(rows)
    assert list(map(len, grids)) == [8, 3] and list(map(len, probes)) == [4, 3]
    if fault == "device":
        rows[-1][0] = rows[0][0]
    elif fault == "duplicate":
        rows[-1][1][2] = rows[0][1][2]
    elif fault == "chronology":
        rows[-1], rows[-2] = rows[-2], rows[-1]
    elif fault == "coverage":
        rows[-1][3].pop()
    else:
        rows.pop()
    with pytest.raises(ValueError):
        history._split(rows)


def test_no_concurrent_studies_no_links_no_implicit_creation_on_replay(tmp_path):
    store = tmp_path / "store"
    with history._exclusive(store), pytest.raises(BlockingIOError), history._exclusive(store):
        pytest.fail("overlapping studies")
    link = tmp_path / "link"
    link.symlink_to(store, target_is_directory=True)
    with pytest.raises(ValueError), history._exclusive(link):
        pytest.fail("state alias")
    with pytest.raises(ValueError, match="missing"):
        history._save(store, "e"*64, {}, restart=True)


def test_checkpoint_refuses_changed_fit_and_foreign_origin(tmp_path):
    store, target = tmp_path / "store", tmp_path / "received"
    report = {"scope": history.KIND, "serving_authorized": False, "example": [1]}
    digest = sha(encode(report))
    assert history._save(store, digest, report, restart=False) == report
    assert history._save(store, digest, report, restart=True) == report
    with pytest.raises(ValueError, match="drift"):
        history._save(store, digest, dict(report, example=[2]), restart=False)
    memory = experience.Memory(store / "offline-training")
    assert len(list(memory.entries(kind=history.KIND))) == 1
    package = memory.export(tmp_path / "data.zip")
    experience.Memory(target / "offline-training").import_file(package)
    with pytest.raises(ValueError, match="drift"):
        history._save(target, digest, report, restart=True)


def test_reject_duplicate_keys_untrusted_and_incomplete_index(tmp_path):
    index = tmp_path / "inputs.json"
    values = {k: sha(encode(k)) for k in history.TRAIN + history.TEST}
    bad = deepcopy(values)
    bad["odd"] = bad["pair"]
    for data in (b'{"cuda":"1","cuda":"2"}', b'{"a":NaN}', encode(bad), b"{}"):
        index.write_bytes(data)
        with pytest.raises(ValueError):
            history.run(tmp_path, index, sha(data), tmp_path / "private")
    index.write_bytes(encode(values))
    with pytest.raises(ValueError, match="untrusted"):
        history.run(tmp_path, index, "0"*64, tmp_path / "private")
