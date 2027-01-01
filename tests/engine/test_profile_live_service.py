"""Fresh-ticket boundaries. All HTTP traces here are simulated on the CPU."""

import json
from types import SimpleNamespace
from zipfile import ZipFile

import pytest
from test_paired_35b import loopback  # noqa: F401
from test_profile_live_counters import (  # noqa: F401
    _candidate,
    _cases,
    archive,
    live,
    split,
    study,
)
from test_profile_prefix_restart import _readings, _setup

from ironmule import layout_policy
from ironmule._experience_store import encode, sha
from lab.portable_gpu import cuda_dream, generation_history, generations
from lab.portable_gpu import profile_live_receiver as receiver
from lab.portable_gpu import profile_live_service as service
from lab.portable_gpu import profile_live_worker as worker


def _fixture(monkeypatch, root):
    review = service.recheck
    ticket = dict(version=review.VERSION, **review.paired.DENY)
    ticket.update({k: sha(k.encode()) for k in review.FIELDS})
    card = {
        "arch": "x86_64",
        "device_sha256": ticket["device"],
        "gpu": "NVIDIA RTX A6000",
        "cc": "8.6",
        "cpu": "test",
        "driver": "test",
        "vram_mib": 48000,
    }
    monkeypatch.setattr(cuda_dream, "_hardware", lambda: card)
    monkeypatch.setattr(service, "sources", list)
    monkeypatch.setattr(service.bridge, "package", lambda *_: b"package")
    for d, key in [("screening", "j8_receipt"), ("pair", "j16_receipt")]:
        (root / d).mkdir()
        (root / d / "panel.zip").write_bytes(key.encode())
    raw = encode(ticket)
    (root / "live-ticket.json").write_bytes(raw)
    for name, value in zip(
        service.KEYS, (sha(raw), ticket["study"], ticket["tip"]), strict=True
    ):
        monkeypatch.setenv(name, value)
    return card, ticket["j8_receipt"], ticket["j16_receipt"]


def test_reuse_requires_rebinding_every_input(tmp_path, monkeypatch):
    card, a, b = _fixture(monkeypatch, tmp_path)
    checked = []

    def grade(raw, **kw):
        checked.append(sha(raw))
        return dict(
            **service.anchors(),
            hardware=card,
            header=service.binding.HEADER,
            j8=a,
            j16=b,
            comparisons=[198, 18],
            g2=False,
            serving_authorized=False,
        )

    monkeypatch.setattr(service.recheck, "recheck", grade)

    def audit():
        return service.audit(tmp_path, card, a, b)

    result = audit()
    result["profile_live"]["study"] = a
    assert audit()["profile_live"] == service.anchors()
    assert len(checked) == 1
    for target in ("live-ticket.json", "screening/panel.zip", "pair/panel.zip"):
        path = tmp_path / target
        old = path.read_bytes()
        path.write_bytes(old + b" ")
        with pytest.raises(ValueError):
            audit()
        path.write_bytes(old)
    for key in service.KEYS:
        with monkeypatch.context() as change:
            change.delenv(key)
            with pytest.raises(ValueError):
                audit()
            change.setenv(key, sha(b"replacement"))
            with pytest.raises(ValueError):
                audit()
    with pytest.raises(ValueError):
        service.audit(tmp_path, card, b, a)
    with pytest.raises(ValueError):
        service.audit(tmp_path, dict(card, device_sha256=sha(b"switched")), a, b)
    monkeypatch.setattr(service.bridge, "package", lambda *_: b"changed")
    with pytest.raises(ValueError):
        audit()
    assert len(checked) == 1


@pytest.mark.parametrize(
    "damage",
    ["claims-g2", "order", "during", "missing", "wrong-device", "changed-count"],
)
def test_grade_must_still_match_at_return(tmp_path, monkeypatch, damage):
    card, a, b = _fixture(monkeypatch, tmp_path)

    def grade(raw, **kw):
        report = dict(
            **service.anchors(),
            hardware=card,
            header=service.binding.HEADER,
            j8=a,
            j16=b,
            comparisons=[198, 18],
            g2=False,
            serving_authorized=False,
        )
        if damage == "claims-g2":
            report["g2"] = True
        elif damage == "order":
            report.update(j8=b, j16=a)
        elif damage == "during":
            (tmp_path / "pair/panel.zip").write_bytes(b"edited")
        elif damage == "missing":
            report.pop("serving_authorized")
        elif damage == "wrong-device":
            report["hardware"] = dict(card, device_sha256="b" * 64)
        else:
            report["comparisons"] = [197, 18]
        return report

    monkeypatch.setattr(service.recheck, "recheck", grade)
    with pytest.raises(ValueError):
        service.audit(tmp_path, card, a, b)


def test_no_stale_or_ambiguous_names_can_qualify(tmp_path, monkeypatch):
    card, a, b = _fixture(monkeypatch, tmp_path)
    info = service.anchors()
    for stale in (
        *service.CLOSED,
        "0" * 64,
        service.binding.HEADER,
        service.binding.PIN,
        service.panel.BUILD,
        service.pair.BUILD,
        card["device_sha256"],
        info["tip"],
        None,
        True,
    ):
        for first, second in ((a, stale), (stale, b)):
            with pytest.raises(ValueError):
                service.receipts(info, card, first, second)
    for bad in (
        dict(info, study=a),
        dict(info, study=info["tip"]),
        dict(info, version=False),
        dict(info, g2=True),
    ):
        with pytest.raises(ValueError):
            service.receipts(bad, card, a, b)
    with pytest.raises(ValueError):
        service.receipts(info, dict(card, cc="8.9"), a, b)


def test_external_build_checkpoint_is_required_even_for_consistent_relabelling(
    tmp_path,
):
    ticket, parent = sha(b"ticket"), sha(b"G1")
    images = {name: sha(name.encode()) for name in layout_policy.NATIVE.values()}
    pin = service.screen_pin(images, ticket, parent)

    def transfer(path, binary):
        with ZipFile(path, "x") as z:
            z.writestr("9/archive.json", b"{}")
            z.writestr(
                "10/archive.json",
                encode({"screen": {"live_preflight": {"binary": binary}}}),
            )
        return [(None, parent), (path, sha(path.read_bytes()))]

    valid = transfer(tmp_path / "trial.zip", images)
    assert receiver._screens(valid, [pin], ticket) == [pin]
    edited = transfer(
        tmp_path / "edited.zip", {**images, "libggml-cuda.so": sha(b"other")}
    )
    for chain, pins, key in (
        (edited, [pin], ticket),
        (valid, [], ticket),
        (valid, [pin], "1" * 64),
        ([(None, sha(b"G1-b")), valid[1]], [pin], ticket),
    ):
        with pytest.raises(ValueError):
            receiver._screens(chain, pins, key)


def test_historical_review_never_accepts_http_or_unpinned_trials():
    options = {
        "release": None,
        "hardware": {},
        "digest": None,
        "study": None,
        "tip": None,
        "ticket": None,
        "bundle": None,
        "worker": None,
        "panel_zip": None,
        "pair_zip": None,
        "bundles": [(None, None)],
    }
    with pytest.raises(ValueError, match="history scope"):
        receiver.review(None, None, **options, historical=True)
    options["bundles"] *= 2
    with pytest.raises(ValueError, match="history scope"):
        receiver.review(None, None, **options)


@pytest.mark.parametrize(
    "name",
    [
        "im/../bad",
        "im//unsafe",
        "im/./x",
        "im/x\nfile",
        "/other",
        "im/\\x",
        "im/.",
        "im/a b",
    ],
)
def test_worker_rejects_resealed_path_ambiguity(name):
    files = {k: b"data" for k in worker.STATIC}
    files[name] = b"code"
    files[worker.INVENTORY] = worker.worker._manifest(files)
    with pytest.raises(ValueError, match="service members"):
        worker.check(files, sha(worker.worker._pack(files)))


def test_worker_binds_all_current_forecast_and_credit_sources():
    """Prevent a stale observer from rejecting the first real generation after upload."""
    from pathlib import Path

    from ironmule import ttft_feedback
    from lab.portable_gpu import profile_contract as contract

    learning = [*generations.performance.sources(), Path(ttft_feedback.__file__),
                Path(ttft_feedback.ttft_credit.__file__)]
    assert sorted(contract.LIVE_LEARNING) == sorted(
        "im/" + p.relative_to(worker.worker.ROOT).as_posix() for p in learning)
    assert receiver.LEARNING == {generations.performance.FIELD: generations.performance.VERSION,
                                 "live_credit": ttft_feedback.LIVE_CREDIT}
    assert len(set(worker.DEPENDENCIES)) == len(worker.DEPENDENCIES)
    for path in worker.DEPENDENCIES:
        assert path.startswith(("im/ironmule/", "im/ironmule_product/", "im/lab/portable_gpu/"))
        assert Path(path).suffix == ".py" and ".." not in Path(path).parts


def test_resealed_template_cannot_omit_or_replace_one_runtime_dependency():
    frozen = worker.worker
    inputs = {k: b"data" for k in worker.STATIC}
    inputs.update({frozen.LAB + k + ".py": b"source" for k in worker.GENERATION})
    inputs.update({frozen.LAB + k: v for k, v in worker.binding.sources().items()})
    inputs.update({k: frozen._read(frozen.ROOT / k[3:]) for k in worker.DEPENDENCIES})

    def reseal(data):
        files = {**data, worker.INVENTORY: frozen._manifest(data)}
        return worker.check(files, sha(frozen._pack(files)))

    assert reseal(inputs) == sha(frozen._manifest(inputs))
    for key in ("im/ironmule/ggml_recurrent.py", "im/ironmule/performance_learning.py"):
        with pytest.raises(ValueError, match="runtime dependency mismatch"):
            reseal({k: v for k, v in inputs.items() if k != key})
        with pytest.raises(ValueError, match="runtime dependency mismatch"):
            reseal({**inputs, key: inputs[key] + b"\n"})


def test_restart_requires_each_prefix_shape_even_when_totals_are_intact(
    live,  # noqa: F811
    loopback,  # noqa: F811
    monkeypatch,
    tmp_path,
):
    scope = live["scope"]
    rows = _readings(_candidate(live, 0))
    for i, worker_state in enumerate(rows[2:], 1):
        worker_state["prefill"]["profile_mmq_rows"].update({"52": 39 * i, "29": 39 * i})
    pending, opened = _setup(loopback, monkeypatch, [rows])
    args = SimpleNamespace(state=tmp_path, model=None, timeout=10)
    with generations._checked(args, None, {}, None, scope, True) as (_, snapshot):
        raw = encode(snapshot)
    assert opened == [scope] and not pending
    generation_history.check_canary(json.loads(raw), scope)
    for index in (1, 2):
        bad = json.loads(raw)
        shapes = bad["prefix_canary"][index]["worker"]["prefill"]["profile_mmq_rows"]
        shapes["29"] -= 39
        shapes["52"] += 39
        with pytest.raises(ValueError, match="unmatched live MMQ prefix shapes"):
            generation_history.check_canary(bad, scope)
