"""One private, finite Dream experiment. It can request a probe, never deploy it.

Keep the latest ticket outside the state directory. A restart is read-only.
The worker must never execute an outstanding ticket twice. Report a lost
worker as a failure. The separate qualification protocol remains mandatory.
"""

from __future__ import annotations

from pathlib import Path

from ironmule import experience, layout_policy, ttft_policy, wave_policy
from ironmule._experience_store import DB, KEY, encode, locked, sha

from . import dream_learning as learn
from . import paired_watch

require = learn.require
BUDGET = 4
FAILURES = (
    "crash",
    "timeout",
    "wrong_output",
    "unsupported",
    "cancelled",
    "invalid_sample",
)
MAX_PROBES = 2 * BUDGET + 2


def _design(champion, screen):
    paired_watch._scope(champion)
    require(
        screen["protocol"] == layout_policy.PROTOCOL
        and screen["champion"] == sha(encode(champion))
        and screen["wave"]["load"] == wave_policy.LOAD
        and screen["wave"]["stagger"] == 7
        and encode(screen["baseline"]) == encode(ttft_policy.DEFAULT)
        and screen["rows"] == [],
        "not an unopened mirrored screen",
    )
    plans = ttft_policy._load_design(screen)
    ordered = {(plan["stripe_map"][0], plan["packed"]): plan for plan in plans}
    require(len(plans) == 6 and set(ordered) == set(learn.ACTIONS), "incomplete design")
    return [ordered[a] for a in learn.ACTIONS]


def _validate(sample, reference, plan, binary):
    ttft_policy.check_sample(sample, reference)
    ttft_policy.check_dispatch(sample, plan)
    require(
        sample["mixed"]["stagger"]["split"] == 7
        and sample["mixed"]["split"] == [2, 10],
        "workload",
    )
    layout_policy.execution(sample, plan, binary)


def _schedule(champion, screen, model):
    plans = _design(champion, screen)
    learn._predict(model, {})  # Reject an unusable fit before issuing any ticket.
    seen = set()
    opened, repeated = {}, {}
    reference = prediction = None
    for i in range(MAX_PROBES):
        if i in (0, MAX_PROBES - 1):
            phase, action = "control", None
        elif i <= BUDGET:
            phase, action = "open", learn.next_test(model, opened)
            require(action in learn.ALL and action not in opened, "repeated action")
        else:
            if prediction is None:
                prediction = learn.forecast(model, opened)
            phase, action = "check", list(reversed(opened))[len(repeated)]
        plan = screen["baseline"] if action is None else plans[action]
        binary = champion["binary"] if action is None else screen["screen_binary"]
        # The reverse forecast is committed before the first repeat, then held fixed.
        request = dict(
            phase=phase,
            ordinal=i,
            action=action,
            plan=plan,
            binary=binary,
            prediction=prediction,
            **learn.DENY,
        )
        answer = yield request
        if set(answer) == {"failure"} and answer["failure"] in FAILURES:
            return dict(
                status="stopped", failure=answer["failure"], ordinal=i, **learn.DENY
            )
        require(set(answer) == {"sample"}, "invalid response")
        sample = answer["sample"]
        try:
            _validate(sample, reference, plan, binary)
        except (KeyError, ValueError, TypeError, IndexError, ArithmeticError):
            return dict(
                status="stopped", failure="invalid_sample", ordinal=i, **learn.DENY
            )
        fingerprint = sha(encode(sample))
        if fingerprint in seen:
            return dict(
                status="stopped", failure="duplicate_repeat", ordinal=i, **learn.DENY
            )
        seen.add(fingerprint)
        if i == 0:
            reference = sample
        elif action is not None:
            rows = opened if phase == "open" else repeated
            rows[action] = learn.mirror._cost(sample)
    if all(opened[j] == repeated[j] for j in opened):
        return dict(status="stopped", failure="duplicate_repeat", **learn.DENY)
    analysis = learn.check(model, opened, prediction, repeated)
    return dict(status="review", order=list(opened), analysis=analysis, **learn.DENY)


def _advance(schedule, answer):
    try:
        return {"request": schedule.send(answer)}
    except StopIteration as finished:
        return {"result": finished.value}


def step(path, champion, screen, model, *, ticket=None, reply=None):
    """Start once, submit exactly one answer or verify a restart using the current ticket.

    Bind every response to a single issued plan. Never auto-retry a timeout, a
    bad sample or a process crash. All rows can be derived again from the chain.
    """
    path = Path(path).absolute()
    require(path == path.resolve(), "redirected state")
    scope = {
        "champion": sha(encode(champion)),
        "screen": sha(encode(screen)),
        "model": sha(encode(model)),
        "version": learn.VERSION,
    }
    memory = experience.Memory(path / "session")
    with locked(path):
        start = ticket is None
        if start:
            require(
                reply is None and not memory.root.exists(),
                "session already exists or unsolicited reply",
            )
        else:
            require(
                all((memory.root / n).is_file() for n in (DB, KEY)), "missing session"
            )
        schedule = _schedule(champion, screen, model)
        state = _advance(schedule, None)
        tag = "dream.probe.v1"
        deps = []
        if not start:
            rows = list(memory.entries())
            require(
                1 <= len(rows) <= MAX_PROBES + 1 and rows[-1]["id"] == ticket,
                "stale ticket",
            )
            for i, row in enumerate(rows):
                require(
                    row["kind"] == tag
                    and row["scope"] == scope
                    and not row["imported"]
                    and row["dependencies"] == deps
                    and not row["artifacts"],
                    "unexpected session origin",
                )
                answer = row["payload"]["answer"]
                if i:
                    require("request" in state and type(answer) is dict, "extra reply")
                    state = _advance(schedule, answer)
                require(
                    encode(row["payload"])
                    == encode(dict(answer=answer if i else None, **state)),
                    "drift",
                )
                deps = [row["id"]]
            if reply is None:
                return dict(ticket=ticket, **state)
            require(
                "request" in state and type(reply) is dict,
                "already closed or invalid reply",
            )
            state = _advance(schedule, reply)
        key = memory.append(tag, scope, dict(answer=reply, **state), dependencies=deps)
        return dict(ticket=key, **state)


def investigate(path, champion, screen, model, probe):
    """Drive a fresh campaign via a supervisor's isolated probe callback.

    The supervisor owns the device, deadline and process cleanup. This function
    has no provider credentials, rental path or serving authority. A lost
    callback leaves its signed ticket pending for recovery, never a new launch.
    """
    issued = step(path, champion, screen, model)
    for _ in range(MAX_PROBES):
        outcome = probe(issued["ticket"], issued["request"])
        require(type(outcome) is dict, "missing probe reply")
        issued = step(
            path, champion, screen, model, ticket=issued["ticket"], reply=outcome
        )
        if "result" in issued:
            return issued
    raise RuntimeError("Dream exceeded its fixed probe count")


def diagnose_local(args, model, *, deadline):
    """Run one diagnostic on an already supervised device with an existing frozen screen.

    The caller supplies generation arguments and an absolute monotonic deadline.
    Only the mirrored layout protocol is supported. A new review must not be used
    as a substitute for any of the mandatory production measurements.
    """
    import math
    import subprocess
    import time

    from ironmule import ttft_feedback

    from . import (
        champion_store,
        cuda_dream,
        generation_history,
        generations,
        strategy_search,
    )

    require(
        type(deadline) in (float, int)
        and math.isfinite(deadline)
        and deadline > time.monotonic(),
        "no time",
    )
    base = generations.binding(args)
    memory = experience.Memory(experience.directory(args.state))
    h = generation_history.load(memory, base)
    require(
        h.state.active
        and h.champion
        and ttft_feedback.enabled(h.champion)
        and "profile_mmq" not in base["runtime"]
        and generations._evolving(args, base)
        and not generations._progress(h, evolve=True)["blocked"],
        "missing or paused local layout search",
    )
    routes = generations._routes(args, h, memory, base)
    require(routes is not None, "no verified layout routes")
    binary = cuda_dream._binary(args.build)
    screen = ttft_policy.start(
        h.champion,
        h.trials,
        protocol=layout_policy.PROTOCOL,
        routes=routes,
        parent=h.state.active,
        screen_binary=binary,
        active=h.state.active,
        history=h.watch,
    )
    wave = screen["wave"]
    timeout = min(float(args.timeout), 120.0)
    require(
        0 < timeout <= 120 and time.monotonic() + MAX_PROBES * timeout < deadline,
        "incomplete probe budget",
    )
    # Keep one finite investigation for this local parent and revision, even if a caller
    # changes a prior. Never create an entry in the champion or qualification journal.
    scope = sha(encode([base, h.state.active, h.state.revision]))
    path = Path(args.state) / "dream-diagnostic" / scope

    def execute(ticket, request):
        if (
            cuda_dream._hardware() != base["hardware"]
            or champion_store.load(memory, base) != h.state
            or time.monotonic() + timeout >= deadline
        ):
            return {"failure": "cancelled"}
        try:
            sample = strategy_search._probe(
                args,
                path,
                request["plan"],
                f"dream-{ticket}",
                frozen=request["binary"],
                mixed=wave["mixed"],
                lead_protocol=wave.get("lead"),
                stagger=wave["stagger"],
            )
        except subprocess.TimeoutExpired:
            return {"failure": "timeout"}
        except (ValueError, TypeError):
            return {"failure": "invalid_sample"}
        except (RuntimeError, OSError):
            return {"failure": "crash"}
        return {"sample": sample}

    generations._current(args, memory, base, h.state)
    result = investigate(path, h.champion, screen, model, execute)
    generations._current(args, memory, base, h.state)
    return result
