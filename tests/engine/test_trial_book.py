"""Adversarial fixtures only. No CLI path in this test may touch serving."""

import json
from dataclasses import replace

import pytest

from ironmule import trial_book as book
from ironmule._experience_store import sha
from ironmule.experience import Memory
from ironmule.trial_evidence import Pair, Panel, Response, Study
from ironmule.trial_history import Conditions
from ironmule.trial_replay import replay


def h(i):
    return sha(str(i).encode())


def example(ns=80):
    def row(i):
        task = Conditions(h(("sample", i)), h(("width", i)), (1.0, (-1) ** i), 1500)

        def response(a):
            hit = (i + a) % 2 == 0
            elapsed = (ns if i >= 4 else 80) if hit else 105
            calls = (110, elapsed, 100, elapsed, 115, 100)
            return Response(
                h(("arm", a)),
                h((a, i)),
                (
                    Pair(h("stock"), calls, (120,) * 6),
                    Pair(h("parent"), calls, (125,) * 6),
                ),
            )

        return Panel(task, tuple(response(a) for a in range(4)))

    panels = tuple(map(row, range(8)))
    return Study(
        h("hw"),
        h("design"),
        h("model"),
        h("parent"),
        h("protocol"),
        panels[:4],
        panels[4:],
    )


def test_second_order_is_reversed_and_a_single_control_can_veto():
    x = example().training[0].responses[0]
    assert x.label().success and x.cost == 1470
    pair = x.pairs[1]
    near = replace(pair, operator_ns=(110, 80, 100, 100, 115, 100))
    fail = replace(x, pairs=(x.pairs[0], near)).label()
    assert (
        fail.saving > 0.04 and fail.worst == 0 and fail.reward == 0 and not fail.success
    )
    marginal = replace(pair, operator_ns=(100, 96, 100, 96, 100, 100))
    assert replace(x, pairs=(marginal,)).label().success
    sub = replace(pair, operator_ns=(100, 96, 100, 97, 100, 100))
    assert not replace(x, pairs=(sub,)).label().success
    with pytest.raises(ValueError):
        replace(pair, charged_ns=(100,) * 6)
    with pytest.raises(ValueError):
        replace(pair, operator_ns=(True, 80, 100, 80, 110, 100))
    with pytest.raises(ValueError):
        replace(x, pairs=(pair, pair))


def test_disjoint_validation_cannot_rewrite_first_purchase_or_training():
    study = example()
    trained = study.history().dump()
    report, paths = replay(study)
    changed = example(116)
    other, _ = replay(changed)
    assert changed.history().dump() == trained
    assert report["first_choices_sha256"] == other["first_choices_sha256"]
    assert (
        report["metrics"]["plan"]["hits"] == 4 and not other["metrics"]["plan"]["hits"]
    )
    assert report["metrics"]["random"]["paths"] == 96
    assert all(v["hit_rate"] == 1 for k, v in report["metrics"].items() if k != "fixed")
    assert report["metrics"]["fixed"]["hit_rate"] == 0.5
    assert (
        not report["activation_allowed"]
        and not report["g2"]
        and not report["measurement"]
    )
    assert len({x["sample"] for x in paths}) == 4
    first, *rest = study.validation
    for task in (
        replace(first.task, group=study.training[0].task.group),
        replace(first.task, sample=study.training[0].task.sample),
    ):
        with pytest.raises(ValueError):
            replace(study, validation=(replace(first, task=task), *rest))
    with pytest.raises(ValueError):
        replace(
            study, validation=(replace(first, responses=first.responses[::-1]), *rest)
        )
    with pytest.raises(ValueError):
        replace(
            study,
            validation=(replace(first, responses=study.training[0].responses), *rest),
        )


def test_missing_credit_withholds_every_label_and_pauses():
    basis = example()
    panels = tuple(
        replace(x, task=replace(x.task, unit_ns=200)) for x in basis.validation
    )
    report, traces = replay(replace(basis, validation=panels))
    for group in report["metrics"].values():
        assert group["hits"] == 0 and group["timeouts"] == group["paths"]
        assert group["predictions"] == 0 and group["spent_ns"] == 600
    for row in traces:
        for path in row["paths"].values():
            assert len(path["choices"]) == 1 and path["choices"][0]["timeout"]
            assert "result" not in path["choices"][0]


def test_atomic_checkpoint_conflict_import_and_damaged_artifact(tmp_path, monkeypatch):
    memory = Memory(tmp_path / "local")
    data = example().dump()
    digest = sha(data)

    def run(**kw):
        return book.evaluate(data, digest, memory=memory, **kw)

    first = run(count=1)
    tip = first["journal"]["tip"]
    original = memory.verify()
    assert original["entries"] == 2
    assert run(count=1)["journal"]["added"] == 0
    with pytest.raises(ValueError):
        run(count=2, previous=h("old"))
    calls = []
    put = book.store.put

    def fail(*args, **kwargs):
        calls.append(0)
        if len(calls) == 2:
            raise OSError("interrupted")
        return put(*args, **kwargs)

    with monkeypatch.context() as section:
        section.setattr(book.store, "put", fail)
        with pytest.raises(OSError):
            run(previous=tip)
    assert len(calls) == 2 and memory.verify() == original
    resumed = book.evaluate(data, digest, memory=Memory(memory.root), previous=tip)
    assert resumed["journal"]["added"] == 3 and resumed["complete"]
    assert resumed["metrics"] == book.evaluate(data, digest)["metrics"]
    assert memory.verify()["entries"] == 5
    with pytest.raises(ValueError):
        run(count=1)
    with pytest.raises(ValueError):
        run(previous=tip)
    memory.export(tmp_path / "portable")
    imported = Memory(tmp_path / "other")
    imported.import_file(tmp_path / "portable")
    with pytest.raises(ValueError):
        book.evaluate(data, digest, memory=imported)
    with book.store.session(memory.root, write=True) as (db, _):
        db.execute("UPDATE blobs SET data = ? WHERE digest = ?", (data[:-1], digest))
    with pytest.raises(ValueError):
        run()


def test_refuse_noncanonical_invalid_identity_and_unsupported_schema(tmp_path):
    data = example().dump()
    for bad in (
        data[:-1],
        data + b"\n",
        data[:-7],
        data.replace(b"{", b'{"other":null,', 1),
        data.replace(b"isolated-cpu-pairs-v1", b"isolated-cpu-pairs-v2"),
        data.replace(b"A_B_AA", b"B_A_AA"),
        data.replace(b"1500", b"null", 1),
    ):
        with pytest.raises(ValueError):
            book.evaluate(bad, sha(bad))
    alt = replace(example(), hardware=h("new acceleration device")).dump()
    with pytest.raises(ValueError):
        book.evaluate(alt, sha(data))
    path = tmp_path / "replay"
    path.write_bytes(data)
    link = tmp_path / "indirect"
    link.symlink_to(path)
    with pytest.raises(OSError):
        book.read(link)
    assert book.read(path) == data


def test_product_dream_runs_only_an_offline_replay(tmp_path, monkeypatch, capsys):
    from ironmule_product import cli

    monkeypatch.delenv("IRONMULE_EXPERIENCE_DIR", raising=False)

    def forbid(*args, **kwargs):
        raise AssertionError("traffic log or policy touched")

    monkeypatch.setattr("ironmule_product.serving_policy.ServingLog.read", forbid)
    monkeypatch.setattr("ironmule_product.serving_policy.dream", forbid)
    data = example().dump()
    source = tmp_path / "study.json"
    source.write_bytes(data)
    root = tmp_path / "state"
    args = [
        "--state-dir",
        str(root),
        "--replay-cpu",
        str(source),
        "--sha256",
        sha(data),
    ]
    observer = [*args]
    observer[2] = "--control-risk"
    assert cli.dream_cmd(observer) == 0
    check = json.loads(capsys.readouterr().out)
    assert not root.exists() and not check["stored"] and check["votes"] == 0
    assert check["observations"]["n"] == 4 * 4 * 2 * 2
    assert check["input_sha256"] == sha(data)
    for bad in (
        observer[:-2],
        [*observer, "--through", "2"],
        [*observer, "--previous", h("stale")],
        [*observer, "--replay-cpu", str(source)],
    ):
        with pytest.raises(SystemExit):
            cli.dream_cmd(bad)
    assert cli.dream_cmd([*args, "--dry-run"]) == 0
    preview = json.loads(capsys.readouterr().out)
    assert not root.exists() and not preview["stored"]
    assert cli.dream_cmd([*args, "--through", "2"]) == 0
    partial = json.loads(capsys.readouterr().out)
    assert partial["completed"] == 2 and not partial["complete"]
    assert cli.dream_cmd([*args, "--previous", partial["journal"]["tip"]]) == 0
    done = json.loads(capsys.readouterr().out)
    assert done["complete"] and done["stored"] and not done["activation_allowed"]
    assert done["metrics"] == preview["metrics"]
    assert [x.name for x in root.iterdir()] == ["experience"]
    for bad in (args[:-2], [*args, "--capacity", "2"], ["--through", "1"]):
        with pytest.raises(SystemExit):
            cli.dream_cmd(bad)
    assert source.read_bytes() == data
