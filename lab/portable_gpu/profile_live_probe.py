"""One disposable process per role for the unranked live 55/26 preflight.

The parent pins the GGUF, current champion, device and complete frozen images.
A separate invocation checks the selected specialization before confirmation.
Only answer digests and synchronized host submissions leave either process.
"""

from __future__ import annotations

import os

from ironmule import evolution, layout_policy, ttft_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import profile_live_binding as binding
from . import profile_live_recheck as review

VERSION = "live-y-preflight-v1"
CUDA = "libggml-cuda.so"
DENY = {"g2": False, "serving_authorized": False}


def _require(ok, reason):
    if not ok:
        raise ValueError(f"unverified live prefix preflight ({reason})")


def _digest(value):
    return type(value) is str and DIGEST.fullmatch(value) is not None


def _plan(candidate, plan):
    evolution.validate(plan)
    if candidate:
        _require(
            "layout" not in plan
            and ttft_policy.profile_regroup(plan)
            and plan["tile"] == plan["triple"] == 0,
            "candidate plan",
        )
    else:
        _require(encode(plan) == encode(ttft_policy.DEFAULT), "control plan")


def isolated(engine, tokenizer):
    """Run only inside strategy_probe, before timing or warming an engine."""
    from ironmule.ggml_binary import loaded_objects

    from . import cuda_dream

    env = os.environ
    role, _, expected = env.get("IRONMULE_J8_PROBE", "").partition("/")
    candidate = role == "candidate"
    ticket = env.get("IRONMULE_LIVE_PREFLIGHT")
    panels = [env.get(f"IRONMULE_PROFILE_{key}") for key in ("MMQ", "PAIR")]
    _require(
        role in ("control", "candidate")
        and _digest(expected)
        and _digest(ticket)
        and ticket == env.get("IRONMULE_PROFILE_LIVE")
        and all(_digest(pin) for pin in panels)
        and len({ticket, *panels}) == 3
        and env.get("IRONMULE_PROFILE_SHORT") == ttft_policy.SHORT_WAVE
        and env.get("IRONMULE_PROFILE_PREFIX") == ttft_policy.PREFIX
        and engine._moe_burst is candidate,
        "worker assignment",
    )
    plan = {}
    for key in ttft_policy.DEFAULT:
        name = (
            "GGML_CUDA_GRAPH_OPT" if key == "graph" else "IRONMULE_MOE_" + key.upper()
        )
        value = env.get(name)
        _require(
            value is not None
            and value.isascii()
            and value.isdigit()
            and str(int(value)) == value,
            "missing or ambiguous strategy",
        )
        plan[key] = int(value)
    _plan(candidate, plan)
    native = loaded_objects(engine.L.llama_cpp._lib)
    card = cuda_dream._hardware()
    proof = review.probe(engine, tokenizer, candidate=candidate, expected=expected)
    _require(
        native == loaded_objects(engine.L.llama_cpp._lib)
        and card == cuda_dream._hardware(),
        "changed mapped libraries or device",
    )
    return {
        **proof,
        "native": native,
        "hardware": sha(encode(card)),
        "ticket": ticket,
        "panels": panels,
        "plan": plan,
    }


def _selection(champion, screen, binary, plan):
    from . import paired_watch, profile_watch

    runtime = champion["runtime"]
    _require(
        "strategy" not in champion
        and "profile_live" in runtime
        and runtime["profile_mmq"]["version"] == "j8-j16-live-y-v1"
        and runtime["profile_live"]["version"] == review.VERSION
        and not profile_watch.assigned(champion)
        and champion["gguf_sha256"] == paired_watch.MODEL_SHA256
        and screen["champion"] == sha(encode(champion))
        and screen["protocol"] == ttft_policy.POOLED
        and screen["paired_prefix"] == ttft_policy.PREFIX
        and all(
            encode(screen[k]) == encode(runtime[k])
            for k in (
                "profile_mmq",
                "profile_pair",
                "profile_live",
                "short_wave",
                "before_send",
                "paired_prefix",
            )
        )
        and set(binary) == set(champion["binary"]) == set(layout_policy.NATIVE.values())
        and binary[CUDA] != champion["binary"][CUDA],
        "parent or image identity",
    )
    for image in (binary, champion["binary"]):
        layout_policy.native(image)
    _plan(False, screen["baseline"])
    if plan is None:
        chosen = dict(screen["baseline"], burst=1, stripe=8)
        stage = "screen"
    else:
        first = screen.get("live_preflight")
        _require(
            type(first) is dict and type(first.get("binary")) is dict,
            "missing screen preflight",
        )
        verify(first, champion, screen, first["binary"])
        _require(
            binary[CUDA] != first["binary"][CUDA]
            and encode(ttft_policy.winner(screen)) == encode(plan),
            "different specialization",
        )
        chosen = plan
        stage = "specialist"
    _plan(True, chosen)
    return {
        "version": VERSION,
        "stage": stage,
        "champion": screen["champion"],
        "binary": binary,
        "plan": chosen,
        **DENY,
    }


def _proof(data, champion, binary, role, plan):
    runtime = champion["runtime"]
    expected = {
        "role": role,
        "binary": binary[CUDA],
        "native": layout_policy.native(binary),
        "hardware": sha(encode(champion["hardware"])),
        "ticket": runtime["profile_live"]["ticket"],
        "panels": [runtime[k]["panel"] for k in ("profile_mmq", "profile_pair")],
        "plan": plan,
        **DENY,
    }
    _require(type(data) is dict, "missing proof")
    answers = data.get("answers")
    _require(
        type(answers) is list
        and len(answers) == 2
        and all(map(_digest, answers))
        and answers[0] != answers[1],
        "answers",
    )
    expected["answers"] = answers
    if role == "candidate":
        rows = data.get("snapshots")
        _require(type(rows) is list and len(rows) == 3, "missing dispatch")
        expected.update(snapshots=rows, submissions=binding.check_prefix(*rows))
    _require(encode(data) == encode(expected), "mismatched probe")
    return answers


def verify(receipt, champion, screen, binary, *, plan=None):
    """Reconstruct evidence against the expected frozen images. No timing data is allowed."""
    identity = _selection(champion, screen, binary, plan)
    _require(
        type(receipt) is dict
        and set(receipt) == {*identity, "control", "candidate"}
        and encode({k: receipt[k] for k in identity}) == encode(identity),
        "selection",
    )
    control = _proof(
        receipt["control"], champion, champion["binary"], "control", screen["baseline"]
    )
    candidate = _proof(
        receipt["candidate"], champion, binary, "candidate", identity["plan"]
    )
    _require(control == candidate, "answer divergence")
    if plan is not None:
        _require(
            control == screen["live_preflight"]["control"]["answers"],
            "changed reference answers",
        )
    return receipt


def run(args, folder, champion, screen, *, plan=None):
    """Preflight an existing frozen screen or the nominated, frozen specialization."""
    from . import cuda_dream, strategy_search

    binary = cuda_dream._binary(args.build)
    receipt = _selection(champion, screen, binary, plan)
    runtime = champion["runtime"]
    _require(
        os.environ.get("IRONMULE_PROFILE_LIVE") == runtime["profile_live"]["ticket"]
        and os.environ.get("IRONMULE_PROFILE_MMQ") == runtime["profile_mmq"]["panel"]
        and os.environ.get("IRONMULE_PROFILE_PAIR") == runtime["profile_pair"]["panel"]
        and (plan is not None or not screen["rows"]),
        "stale assignment or late screen",
    )
    for role, frozen, selected in (
        ("control", champion["binary"], screen["baseline"]),
        ("candidate", binary, receipt["plan"]),
    ):
        _require(
            cuda_dream.file_sha256(str(args.model)) == champion["gguf_sha256"]
            and cuda_dream._hardware() == champion["hardware"],
            "model or hardware",
        )
        receipt[role] = strategy_search._probe(
            args,
            folder,
            selected,
            f"live-{receipt['stage']}-{role}",
            frozen=frozen,
            profile_role=role,
            paired_prefix=screen["paired_prefix"],
            mixed_decode="mixed_decode" in runtime,
            preflight=True,
        )
        _proof(receipt[role], champion, frozen, role, selected)
    _require(
        cuda_dream.file_sha256(str(args.model)) == champion["gguf_sha256"]
        and cuda_dream._binary(args.build) == binary,
        "changed model or build",
    )
    return verify(receipt, champion, screen, binary, plan=plan)
