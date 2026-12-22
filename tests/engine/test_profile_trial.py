"""CPU-only checks of the isolated panel receipt and the two serving probe arms."""

from types import SimpleNamespace

import pytest

from ironmule import ggml_binary
from ironmule._experience_store import encode, sha
from ironmule_product import ggml_bridge
from lab.portable_gpu import kernel_profile, paired_35b, profile_repeat, profile_trial, profile_watch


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
    base = {"hardware": dict(hardware, arch="x86_64"), "runtime": {}}
    yield SimpleNamespace(state=tmp_path / "state"), base, digest, proof
    profile_trial._regrade.cache_clear()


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
    for digest in (profile_trial.PRIOR, profile_trial.REPEAT, profile_trial.THIRD):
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
                                  ironmule_profile_mmq_calls=lambda: state.calls)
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
