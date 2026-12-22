"""CPU-only checks of the isolated panel receipt and the two serving probe arms."""

from types import SimpleNamespace

import pytest

from ironmule import ggml_binary
from ironmule._experience_store import encode, sha
from ironmule_product import ggml_bridge
from lab.portable_gpu import kernel_profile, paired_35b, profile_pair_panel, profile_repeat, profile_trial, profile_watch


@pytest.fixture
def panel(tmp_path, monkeypatch):
    root = tmp_path / "screening"
    root.mkdir()
    (root / "panel.zip").write_bytes(b"synthetic panel")
    (root / "panel.json").write_bytes(b"synthetic build")
    digest = sha((root / "panel.zip").read_bytes())
    build = sha((root / "panel.json").read_bytes())
    hardware = dict(gpu="NVIDIA RTX A6000", cc="8.6", device_sha256="b" * 64,
                    cpu="test CPU", driver="test driver", vram_mib=49140)
    proof = {"hardware": hardware, "receipt": digest, "build": build, "isolated_pick": "fixed-k",
             "summary": {"fixed-k": {"wins": 180, "worst": .01, "ties": 0, "losses": 0}}}

    def verify(path, receipt, directory, *, spec_digest):
        assert (path, receipt, directory, spec_digest) == (root / "panel.zip", digest, root, build)
        return proof

    monkeypatch.setattr(profile_trial, "BUILD", build)
    monkeypatch.setattr(profile_repeat, "verify", verify)
    pair = tmp_path / "pair"
    pair.mkdir()
    (pair / "panel.zip").write_bytes(b"synthetic copy panel")
    (pair / "panel.json").write_bytes(b"synthetic copy build")
    pair_digest = sha((pair / "panel.zip").read_bytes())
    pair_build = sha((pair / "panel.json").read_bytes())
    proof["copy"] = {"hardware": hardware, "isolated_pick": "fixed-pair",
                     "summary": {"fixed-pair": {"wins": 18, "losses": 0, "ties": 0, "worst": .01}}}

    def verify_pair(path, receipt, directory, *, spec_digest):
        assert (path, receipt, directory, spec_digest) == (pair / "panel.zip", pair_digest, pair, pair_build)
        return proof["copy"]

    monkeypatch.setattr(profile_trial, "PAIR_BUILD", pair_build)
    monkeypatch.setattr(profile_pair_panel, "verify", verify_pair)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", pair_digest)
    base = {"hardware": dict(hardware, arch="x86_64"), "runtime": {}}
    yield SimpleNamespace(state=tmp_path / "state"), base, digest, proof
    profile_trial._regrade.cache_clear()
    profile_trial._regrade_pair.cache_clear()


@pytest.mark.parametrize("fault", ["device", "loss", "tie", "wins", "pick", "prior", "missing", "same"])
def test_require_both_local_panels(panel, monkeypatch, fault):
    args, base, digest, proof = panel
    paired = proof["copy"]
    if fault == "device":
        paired["hardware"] = dict(paired["hardware"], driver="different")
    elif fault == "pick":
        paired["isolated_pick"] = None
    elif fault == "prior":
        monkeypatch.setenv("IRONMULE_PROFILE_PAIR", profile_trial.FOURTH)
    elif fault == "missing":
        monkeypatch.delenv("IRONMULE_PROFILE_PAIR")
    elif fault == "same":
        monkeypatch.setenv("IRONMULE_PROFILE_PAIR", digest)
    else:
        score = paired["summary"]["fixed-pair"]
        score[{"wins": "wins", "loss": "losses", "tie": "ties"}[fault]] = 1
    with pytest.raises(ValueError):
        profile_trial.bind(args, base, digest)
    assert not base["runtime"]


@pytest.mark.parametrize("name", ["panel.json", "panel.zip"])
def test_recheck_pair_receipt_on_restart(panel, name):
    args, base, digest, _ = panel
    profile_trial.bind(args, base, digest)
    (args.state.parent / "pair" / name).write_bytes(b"different")
    with pytest.raises(ValueError):
        profile_trial.bind(args, base, digest)


@pytest.mark.parametrize("file", ["panel.zip", "panel.json"])
def test_cached_panel_is_still_bound_to_both_files(panel, file):
    args, base, digest, _ = panel
    profile_trial.bind(args, base, digest)
    assert base["runtime"]["profile_mmq"]["panel"] == digest
    (args.state.parent / "screening" / file).write_bytes(b"replacement")
    with pytest.raises(ValueError, match="changed panel"):
        profile_trial.bind(args, base, digest)


@pytest.mark.parametrize("field,value", [
    ("gpu", "NVIDIA A40"), ("cc", "8.9"), ("arch", "aarch64"), ("device_sha256", "d" * 64),
    ("cpu", "other CPU"), ("vram_mib", 49139), ("driver", "other driver"),
])
def test_reject_changed_device_or_host(panel, field, value):
    args, base, digest, _ = panel
    base["hardware"][field] = value
    with pytest.raises(ValueError, match="unbound profile|device changed"):
        profile_trial.bind(args, base, digest)
    assert not base["runtime"]


def test_prior_panel_cannot_qualify_even_on_same_card():
    hardware = dict(gpu="NVIDIA RTX A6000", cc="8.6", device_sha256="c" * 64)
    receipt = dict(version=profile_watch.VERSION, header=profile_watch.HEADER, build=profile_watch.BUILD,
                   panel="3" * 64, device=hardware["device_sha256"])
    profile_trial.validate(receipt, hardware)
    with pytest.raises(ValueError, match="unbound profile"):
        profile_trial.validate(dict(receipt, panel=profile_watch.PRIOR), hardware)


    for old in (profile_watch.REPEAT, profile_watch.THIRD):
        with pytest.raises(ValueError, match="unbound profile"):
            profile_trial.validate(dict(receipt, panel=old), hardware)


def test_all_negative_shapes_in_the_three_measurements_are_preserved(panel, tmp_path, monkeypatch):
    _, _, _, proof = panel
    assert profile_trial.regression_rows() == {26}
    assert profile_trial.nominate(proof) == "fixed-k"
    assert profile_trial.HEADER == profile_watch.HEADER
    for digest in (profile_trial.PRIOR, profile_trial.REPEAT, profile_trial.THIRD, profile_trial.FOURTH):
        with pytest.raises(ValueError, match="stale panel"):
            profile_trial.nominate(dict(proof, receipt=digest))
    path = tmp_path / "changed.json"
    path.write_bytes(b"{}")
    monkeypatch.setattr(profile_trial, "FOLLOWUP", path)
    with pytest.raises(ValueError, match="changed MMQ history"):
        profile_trial.nominate(proof)


@pytest.mark.parametrize("wins,worst", [(179, -.001), (179, 0), (180, 0), (179, .01)])
def test_only_the_local_unanimous_nominee_is_eligible(panel, wins, worst):
    args, base, digest, proof = panel
    proof["summary"]["fixed-k"].update(wins=wins, worst=worst)
    with pytest.raises(ValueError, match="did not win locally"):
        profile_trial.bind(args, base, digest)
    assert not base["runtime"]


@pytest.mark.parametrize("protocol", [
    "layout_traces", "width8", "width_search", "stagger_dispatch", "burst_counterprobe",
])
def test_conflicting_trials_cannot_share_a_profile(panel, protocol):
    args, base, digest, _ = panel
    if protocol == "layout_traces":
        args.layout_traces = args.state / "routes.json"
    else:
        base["runtime"][protocol] = True
    with pytest.raises(ValueError, match="conflicting"):
        profile_trial.bind(args, base, digest)
    assert "profile_mmq" not in base["runtime"]


@pytest.fixture
def probe(monkeypatch):
    # Real mixed task lists. Only the native image, tokenization and execution are doubles.
    state = SimpleNamespace(loaded=True, library="c" * 64, calls=2**34, clears=0,
                            splits=[], deltas=[39, 39 * 16], answers=[])
    for seed in paired_35b.SEEDS:
        tasks = paired_35b._workload(seed)[1][0]
        state.answers.append([dict(correct=True, digest=sha(encode(task.key))) for task in tasks])

    def clear():
        state.clears += 1

    def template(messages, **options):
        assert options == dict(tokenize=True, add_generation_prompt=True, enable_thinking=False)
        assert len(messages) == 1 and messages[0]["role"] == "user"
        return [messages[0]["content"]]

    def run(engine, tokenizer, tasks, split, prompts):
        index = len(state.splits)
        assert state.clears == index + 1
        assert tasks == paired_35b._workload(paired_35b.SEEDS[index])[1][0]
        assert prompts == [[task.prompt] for task in tasks] and len(prompts) == 16
        state.splits.append(split)
        state.calls += state.deltas[index]
        return state.answers[index]

    state.image = SimpleNamespace(ironmule_profile_mmq_sha256=lambda: profile_watch.HEADER.encode(),
                                  ironmule_profile_mmq_calls=lambda: state.calls,
                                  ironmule_profile_pair_calls=lambda: 39 * 2)
    engine = SimpleNamespace(L=SimpleNamespace(llama_cpp=SimpleNamespace(_lib=object())), _clear=clear)
    tokenizer = SimpleNamespace(apply_chat_template=template)
    monkeypatch.setattr(ggml_binary, "loaded_objects", lambda lib: {"backend/CUDA": state.library})
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda engine: (state.image, state.loaded))
    monkeypatch.setattr(kernel_profile, "_run", run)
    monkeypatch.setenv("IRONMULE_J8_PROBE", "candidate/" + state.library)
    state.invoke = lambda: profile_trial.challenge(engine, tokenizer, "a" * 64)
    return state


@pytest.mark.parametrize("role", ["control", "candidate"])
def test_two_staggered_waves_extend_the_same_direct_fingerprint(probe, role, monkeypatch):
    if role == "control":
        monkeypatch.setenv("IRONMULE_J8_PROBE", "control/" + probe.library)
        probe.image = SimpleNamespace()
        probe.deltas = [0, 0]
    assert probe.invoke() == sha(encode(["a" * 64, probe.answers]))
    assert probe.splits == [2, 7]


@pytest.mark.parametrize("fault", ["wrong_library", "unmapped", "wrong_hash", "no_counter", "marked_control"])
def test_frozen_role_and_header_are_checked_before_execution(probe, fault, monkeypatch):
    if fault == "wrong_library":
        probe.library = "d" * 64
    elif fault == "unmapped":
        probe.loaded = False
    elif fault == "wrong_hash":
        probe.image.ironmule_profile_mmq_sha256 = lambda: b"0" * 64
    elif fault == "no_counter":
        del probe.image.ironmule_profile_mmq_calls
    else:
        monkeypatch.setenv("IRONMULE_J8_PROBE", "control/" + probe.library)
    with pytest.raises(ValueError, match="frozen library|profile exports|wrong J8 kernel"):
        probe.invoke()
    assert not probe.splits


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("delta", [-39, 0, 38, 39 * 17])
def test_each_split_requires_whole_layer_dispatches_in_bounds(probe, index, delta):
    probe.deltas[index] = delta
    with pytest.raises(ValueError, match="missing J8 execution"):
        probe.invoke()


@pytest.mark.parametrize("index", [0, 1])
@pytest.mark.parametrize("fault", ["missing", "extra", "incorrect"])
def test_each_split_requires_16_correct_answers(probe, index, fault):
    rows = probe.answers[index]
    if fault == "missing":
        rows.pop()
    elif fault == "extra":
        rows.append(rows[0])
    else:
        rows[-1]["correct"] = False
    with pytest.raises(ValueError, match="incorrect staggered answer"):
        probe.invoke()

@pytest.mark.parametrize("counts", [(0,), (38,), (39, 78), (39, 39, 0)])
def test_direct_copy_proof_cannot_be_silent_or_change_in_mixed_waves(probe, counts):
    readings = iter(counts)
    probe.image.ironmule_profile_pair_calls = lambda: next(readings)
    with pytest.raises(ValueError, match="J16"):
        probe.invoke()


@pytest.mark.parametrize("role,burst,ordered,enabled", [
    ("control", 1, 0, False), ("candidate", 0, 0, False),
    ("candidate", 1, 1, False), ("candidate", 1, 0, True),
])
def test_direct_probe_regroup_matches_worker(monkeypatch, role, burst, ordered, enabled):
    from ironmule.ttft_policy import profile_regroup

    plan = dict(burst=burst, ordered=ordered, gather=0)
    for k, v in plan.items():
        monkeypatch.setenv("IRONMULE_MOE_" + k.upper(), str(v))
    assigned = []
    engine = SimpleNamespace(profile_regroups=0, enable_profile_regroup=lambda: assigned.append(1))
    assert profile_trial._regroup_probe(engine, role) is enabled
    assert (role == "candidate" and profile_regroup(plan)) is enabled
    assert len(assigned) == int(enabled)
    assert not profile_regroup(dict(plan, gather=False))
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "2")
    with pytest.raises(ValueError, match="scheduling plan"):
        profile_trial._regroup_probe(engine, "candidate")
    monkeypatch.setenv("IRONMULE_MOE_GATHER", "0")
    monkeypatch.setenv("IRONMULE_MOE_BURST", "1")
    monkeypatch.setenv("IRONMULE_MOE_ORDERED", "0")
    engine.profile_regroups = 1
    with pytest.raises(ValueError, match="stale"):
        profile_trial._regroup_probe(engine, "candidate")


def test_paired_worker_and_probe_bind_the_same_regroup_counter(monkeypatch):
    header = profile_watch.HEADER
    image = SimpleNamespace(ironmule_profile_mmq_sha256=lambda: header.encode(),
                            ironmule_profile_mmq_calls=lambda: 0,
                            ironmule_profile_pair_calls=lambda: 0)
    monkeypatch.setattr(ggml_bridge, "_cuda_image", lambda engine: (image, True))
    monkeypatch.setenv("IRONMULE_PROFILE_MMQ", "a" * 64)
    monkeypatch.setenv("IRONMULE_PROFILE_PAIR", "b" * 64)
    monkeypatch.setenv("IRONMULE_GGML_REDUCTION_TRIAL", "1")
    enabled = []
    engine = SimpleNamespace(_argmax_only=object(), profile_regroups=0,
                             enable_profile_regroup=lambda: enabled.append(1))
    plan = dict(ordered=0, burst=1, gather=0, tile=0, triple=0)
    for field in ("ordered", "burst", "gather"):
        other = dict(plan, **{field: 1 - plan[field]})
        assert "profile_pair_regroups" not in ggml_bridge._profile_mmq_counter(engine, other)()
    assert not enabled
    read = ggml_bridge._profile_mmq_counter(engine, plan)
    assert enabled == [1] and read()["profile_pair_regroups"] == 0
    engine.profile_regroups = 1
    assert read()["profile_pair_regroups"] == 1
    with pytest.raises(ValueError, match="history"):
        ggml_bridge._profile_mmq_counter(engine, plan)
    engine.profile_regroups = 0
    with pytest.raises(ValueError, match="decreasing"):
        read()


@pytest.mark.parametrize("observed", [(0, 1), (0, 0), (1, 1), (0, 2)])
def test_direct_regroup_only_on_unmatched_seven_prompt_prefix(probe, monkeypatch, observed):
    engine = SimpleNamespace(
        L=SimpleNamespace(llama_cpp=SimpleNamespace(_lib=object())), profile_regroups=0,
        enable_profile_regroup=lambda: None, _clear=lambda: None,
    )
    for k, v in {"BURST": "1", "ORDERED": "0", "GATHER": "0"}.items():
        monkeypatch.setenv("IRONMULE_MOE_" + k, v)

    def serve(engine, tokenizer, tasks, split, prompts, *, staggered):
        index = (2, 7).index(split)
        probe.calls += 39
        engine.profile_regroups = observed[index]
        return probe.answers[index]

    sizes = iter([26, 26, 31, 31, 55, 55, 55, 31] * 4)
    tokenizer = SimpleNamespace(apply_chat_template=lambda *a, **k: [1] * next(sizes))
    monkeypatch.setattr(kernel_profile, "_run", serve)
    if observed == (0, 1):
        assert profile_trial.challenge(engine, tokenizer, "a" * 64, staggered=[]) == sha(encode(["a" * 64, probe.answers]))
    else:
        with pytest.raises(ValueError, match="regroup"):
            profile_trial.challenge(engine, tokenizer, "a" * 64, staggered=[])
