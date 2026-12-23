"""External mixed-transfer checks. Synthetic device and HTTP timings have no performance credit."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import sysconfig
import tempfile
from copy import deepcopy
from pathlib import Path

import pytest
import test_profile_front as front
from test_paired_35b import loopback  # noqa: F401
from test_profile_prefix_watch import _cases, archive, split, study  # noqa: F401
from test_profile_worker import bundle  # noqa: F401

from ironmule._experience_store import sha
from lab.portable_gpu import profile_contract as contract
from lab.portable_gpu import profile_contract_probe as check


def test_private_release_does_not_inherit_the_first_submitted_fingerprints(bundle):  # noqa: F811
    files, raw = bundle
    assert sha(raw) == contract.RELEASE
    assert contract.fingerprints(files) == {
        "code_sha256": "062a96c1868c0573da4e8005c00c7c6f687548ef54605f9a0f8fa4739c0fc87e",
        "generation_code": "9c83cac3826c5683656ac8e429f9fe28968e5ce7c54a40a495e6e47912114a6e",
        "bindings_sha256": contract.BINDINGS,
    }
    for key in (
        "im/ironmule/ttft_policy.py",
        "im/lab/portable_gpu/profile_scalar.py",
        "stage.sh",
    ):
        with pytest.raises(ValueError, match="inventory"):
            contract.fingerprints({**files, key: files[key] + b" "})


def test_independent_pins_and_contiguous_stages(tmp_path):
    raw = tmp_path / "observation"
    raw.write_bytes(b"synthetic")
    device = "a" * 64
    j8, j16 = [(raw, x * 64, tmp_path) for x in "bc"]
    steps = [(raw, x * 64) for x in "def12"]
    assert len(contract.request(device, j8, j16, steps[:4])["bundles"]) == 4
    for args in [
        (device, None, None, []),
        (device, j8, None, steps[:1]),
        (device, j8, j8, []),
        ("0" * 64, j8, j16, []),
        (j8[1], j8, j16, []),
        (device, j8, j16, steps),
        (device, j8, j16, steps[:1] * 2),
        (device, j8, j16, [(raw, "INVALID")]),
    ]:
        with pytest.raises(ValueError):
            contract.request(*args)
    link = tmp_path / "indirect"
    link.symlink_to(raw)
    with pytest.raises(ValueError, match="indirect"):
        contract.request(device, j8, j16, [(link, steps[0][1])])


def _expected():
    from lab.portable_gpu import profile_trial as t

    receipts = {
        "profile_mmq": {"panel": "b" * 64},
        "profile_pair": {"panel": "c" * 64},
        "short_wave": t.SHORT_WAVE,
        "before_send": t.BEFORE,
        "paired_prefix": t.PREFIX,
    }
    sources = {
        "code_sha256": "7" * 64,
        "generation_code": "8" * 64,
        "bindings_sha256": contract.BINDINGS,
    }
    return check._base({"device_sha256": "a" * 64}, receipts, sources)


@pytest.mark.parametrize(
    "key",
    [
        "mixed_decode",
        "code_sha256",
        "generation_code",
        "bindings_sha256",
        "environment_sha256",
        "profile_pair",
        "profile_mmq",
        "trial_proof",
        "paired_prefix",
        "short_wave",
        "before_send",
        "python",
        "device_sha256",
        "gguf_sha256",
        "workloads",
        "unknown",
    ],
)
def test_first_g1_cannot_define_a_different_protocol(key):
    base = _expected()
    scope = dict(deepcopy(base), shape=[256, 64], binary={}, generated_sha256="0" * 64)
    check._match(scope, base)
    if key == "device_sha256":
        scope["hardware"][key] = "1" * 64
    elif key in ("gguf_sha256", "workloads"):
        scope[key] = None
    elif key == "unknown":
        scope["runtime"]["optional_bypass"] = True
    else:
        del scope["runtime"][key]
    with pytest.raises(ValueError, match="different release"):
        check._match(scope, base)


def test_append_only_comparisons_and_immutable_predecessor_bytes(tmp_path):
    first = tmp_path / "1"
    first.mkdir()
    raw = first / "archive.json"
    raw.write_bytes(b"{}")
    before = check._snapshot(first)
    (first / "experience.zip").write_bytes(b"rolling journal")
    assert before == check._snapshot(first)
    parent = {"shape": [256, 64], "status": "passed", "event": "g1", "parent": None}
    previous = [parent]
    child = dict(parent, event="g2", parent="g1", status="veto")
    report = {
        "trials": [parent, child],
        "answers": 1272,
        "import_authorized": False,
        "promotions": 1,
        "reported_winner": "g1",
    }
    check._extension(report, previous, [before], [before, {}])
    raw.write_bytes(b"{ }")
    with pytest.raises(ValueError, match="altered"):
        check._extension(report, previous, [before], [check._snapshot(first), {}])
    raw.write_bytes(b"{}")
    first.rename(tmp_path / "3")
    with pytest.raises(ValueError, match="altered"):
        check._extension(
            report, previous, [before], [check._snapshot(tmp_path / "3"), {}]
        )
    for change in (
        {"answers": 636},
        {"import_authorized": True},
        {"promotions": 2},
        {"reported_winner": "g2"},
        {"trials": [dict(parent, event="other"), child]},
    ):
        with pytest.raises(ValueError):
            check._extension(dict(report, **change), previous, [before], [before, {}])
    for past in ([dict(parent, status="veto")], [parent, dict(child, status="passed")]):
        with pytest.raises(ValueError, match="after stop"):
            check._extension(
                dict(report, trials=past + [child], answers=636 * (len(past) + 1)),
                past,
                [{}] * len(past),
                [{}] * (len(past) + 1),
            )


@pytest.mark.parametrize("width", [1, 4])
def test_both_columns_require_separate_55_26_execution(split, width):  # noqa: F811
    origin = front._libs("8")
    data = front._search(split[0], width)
    data["mixed_decode_test"] = front._receipt(data["scope"], data["champion"], origin)
    report = check._dispatch(data, origin, True)
    assert report["final_pair"] == [[1, 1, 78, 0]] * 2
    assert [row[-1][2] for row in report["scalar_by_column"]] == [78, 78]
    for index in (0, 1):
        changed = deepcopy(data)
        arm = front._candidate(changed, index)
        arm["result"]["quality_waves"][-1]["worker"]["prefill"]["scalar_mmvq"]["calls"][
            2
        ] = 0
        with pytest.raises(ValueError):
            check._dispatch(changed, origin, True)


@pytest.mark.skipif(
    front.lineage.dream._lib() is None, reason="Rust Dream library unavailable"
)
def test_independent_replay_of_seeded_synthetic_rollout(
    bundle,  # noqa: F811
    split,  # noqa: F811
    loopback,  # noqa: F811
    tmp_path,
    monkeypatch,
):
    line = front.lineage
    seed = tmp_path / "seed.json"
    seed.write_bytes(bundle[0]["seed.json"])
    step = line.generations.step
    finish = line.recovery.finish
    parent = tmp_path / "g1.zip"
    chain = []

    def select(args, memory, base, history, *pos, **kw):
        args.seed_evidence = None if history.champion else seed
        return step(args, memory, base, history, *pos, **kw)

    def snapshot(folder, memory, base, h):
        value = finish(folder, memory, base, h)
        if h.state.revision == 1:
            line.cuda_dream._write(
                tmp_path / "status.json", line.generations._status(h)
            )
            chain.append((parent, line.generation_bundle.pack(tmp_path, parent)))
        return value

    monkeypatch.setattr(line.generations, "step", select)
    monkeypatch.setattr(line.recovery, "finish", snapshot)
    front.test_synthetic_rollout_restarts_and_returns_to_g1(
        split, loopback, tmp_path, monkeypatch
    )
    scope = json.loads((tmp_path / "1" / "scope.json").read_bytes())
    base = {
        k: v
        for k, v in scope.items()
        if k not in ("shape", "binary", "generated_sha256")
    }
    successor = tmp_path / "synthetic.zip"
    chain.append((successor, sha(successor.read_bytes())))
    assert len(chain) == 2
    advice = line.journal.advise(seed)
    # Replay the two synthetic, fully packed transfers outside pytest and
    # every simulation patch, including the independent observer subprocess.
    payload, raw = bundle
    with tempfile.TemporaryDirectory() as work:
        root = Path(work) / "stage"
        contract.worker._stage(raw, root, payload)
        script = """
import json,sys,runpy,tempfile
from contextlib import chdir
from pathlib import Path
root = Path.cwd()
im = root / 'im'
helper = runpy.run_path(sys.argv[2])
checker = runpy.run_path(sys.argv[3])
sys.path[:]=[str(im),*sys.path,sys.argv[1]]
sys.meta_path.insert(0,helper['_Local'](im))
from lab.portable_gpu import generation_history
data=json.load(sys.stdin)
with tempfile.TemporaryDirectory() as work:
    with chdir(checker['_watcher'](im,Path(work))):
        advice=generation_history.advise(root / 'seed.json')
        print(json.dumps(checker['_chain'](data['chain'],data['base'],advice)))
"""
        child = subprocess.run(
            [
                sys.executable,
                "-I",
                "-S",
                "-B",
                "-c",
                script,
                sysconfig.get_path("purelib"),
                str(Path(contract.__file__).with_name("profile_worker_probe.py")),
                check.__file__,
            ],
            cwd=root,
            env={
                "HOME": work,
                "PATH": os.defpath,
                "CUDA_VISIBLE_DEVICES": "-1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            },
            input=json.dumps(
                {"chain": [[str(p), d] for p, d in chain], "base": base}
            ).encode(),
            capture_output=True,
            timeout=100,
            check=False,
        )
        assert child.returncode == 0, child.stderr.decode()[-1500:]
        rows = json.loads(child.stdout)
        contract.worker._verify_files(root, payload)
    assert [r["answers"] for r in rows] == [636, 636]
    assert rows[-1]["dispatch"]["final_pair"] == [[1, 1, 78, 0]] * 2
    with pytest.raises(ValueError, match="different release"):
        check._chain(chain[:1], _expected(), advice)
    with pytest.raises(ValueError, match="G1 seed"):
        check._chain(chain[:1], base, dict(advice, archive_sha256="b" * 64))


def test_no_result_can_skip_controls_substitute_bundles_or_grant_authority(tmp_path):
    device, seed, panel, pair, first, last = ("abcdef"[i] * 64 for i in range(6))
    inputs = contract.request(
        device,
        (tmp_path, panel, tmp_path),
        (tmp_path, pair, tmp_path),
        [(tmp_path, first), (tmp_path, last)],
    )
    inputs["sources"] = {"code_sha256": "0" * 64}
    report = {
        "device": device,
        "panel": panel,
        "pair": pair,
        "seed_sha256": seed,
        "transfers": [{"bundle": first}, {"bundle": last}],
        "result": "http_replayed",
        "sources": inputs["sources"],
        "launch_authorized": False,
        "serving_authorized": False,
        "import_authorized": False,
    }
    contract._check_result(report, inputs, seed)
    for k in (
        "panel",
        "pair",
        "device",
        "sources",
        "seed_sha256",
        "result",
        "transfers",
        "launch_authorized",
        "serving_authorized",
        "import_authorized",
    ):
        value = report["transfers"][::-1] if k == "transfers" else True
        with pytest.raises(ValueError):
            contract._check_result({**report, k: value}, inputs, seed)
