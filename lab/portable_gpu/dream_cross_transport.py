"""One non-waiting check after three normal pairs in an isolated CPU worker."""

from unittest.mock import patch

from . import dream_cross as plan
from . import dream_ready_http as http

need = plan.need


def eligible(seq, waiting, head, free):
    # No task IDs, target digits, predictions, future requests or lookahead.
    # Do not displace a prompt that is already using an adjacent KV slot.
    return (
        head is not None
        and free
        and min(free) == seq + 1
        and len(waiting.ids) == len(head.ids)
        and waiting.limit == head.limit
        and all(
            not job.tokens
            and not job.reused
            and not job.reason
            and not job.first_ns
            and job.early_token is None
            and not job.hardware_probe
            and not job.passed_over
            and not (job.cancelled and job.cancelled())
            for job in (waiting, head)
        )
    )


class Cross(http.Trace):
    """Admit one already tokenized FIFO head without moving live KV.

    The bridge registers staged jobs only when the engine actually takes
    them. A and X never run the interception below. E stages without taking
    the head. T and J take the same head and use two calls or one.
    """

    def observe(self, engine, launch, jobs, admit, joins, batch):
        arm, events = self.policy
        # The HTTP clients still start their own clocks before enqueueing.
        # Apply the same rendezvous to every arm, before the first engine
        # call. The nine followers remain blocked until native entry.
        need(
            batch == 0 and self.ready.wait(5) and len(self.arrival) == 7, "initial FIFO"
        )
        joins()
        jobs = [*jobs, *admit(16 - len(jobs))]
        need(len(jobs) == 7, "incomplete initial cohort")
        if arm in ("A", "X"):
            return super().observe(engine, launch, jobs, admit, joins, batch)
        need(
            arm in ("E", "T", "J")
            and batch == 0
            and not engine.gpu_layers
            and not engine.pool
            and not engine.prefix_reuse
            and not engine.policy
            and not engine._moe_ordered
            and not engine.drafter,
            "isolated run",
        )
        held = []
        taking = False
        early = []

        def release(free):
            if taking:
                need(free == 1 and held, "bound head")
                return [held.pop(0)]
            if held:
                need(free >= len(held), "overbooked")
                rows = held[:]
                held.clear()
                return rows
            return admit(free)

        def start(initial, more):
            groups = engine._prefill_groups

            def step(fresh):
                nonlocal taking
                if events or len(fresh) != 7:
                    yield from groups(fresh)
                    return
                blocks = list(groups(fresh))
                pairs = [group for group in blocks if len(group) == 2]
                singles = [group for group in blocks if len(group) == 1]
                need(
                    len(pairs) == 3 and len(singles) == 1 and len(blocks) == 4,
                    "initial shape",
                )
                yield from pairs
                (single,) = singles
                seq, waiting, keep = single[0]
                need(
                    not keep
                    and not waiting.tokens
                    and not held
                    and all(len(j.tokens) == 1 for group in pairs for _, j, _ in group),
                    "late poll boundary",
                )
                opened = self.now()
                joins()
                held.extend(admit(len(engine._free)))
                ready = self.now()
                need(len(held) <= len(engine._free), "capacity")
                head = held[0] if held else None
                accept = arm != "E" and eligible(seq, waiting, head, engine._free)
                events.append([opened, ready, len(held), bool(accept)])
                if not accept:
                    yield single
                    return
                taking = True
                try:
                    (other,) = more(1)
                finally:
                    taking = False
                need(
                    other is head and eligible(seq, waiting, other, engine._free),
                    "changed head",
                )
                with engine._lock:
                    slot, reused = engine._take_sequence(other.ids)
                    need(slot == seq + 1 and not reused, "adjacent cold slot")
                    other.reused = engine._claim(slot, reused)
                extra = (slot, other, 0)
                # The engine's own finally block owns every claimed slot.
                fresh.append(extra)
                early.append(other)
                engine.prompt_tokens += len(other.ids)
                if arm == "J":
                    yield [single[0], extra]
                else:
                    # In this engine the first singleton is held for the final
                    # batch and the following singleton runs immediately.
                    yield [extra]
                    yield single

            with patch.object(engine, "_prefill_groups", step):
                result = launch(initial, more)
            need(len(events) == 1, "missing prefill boundary")
            need(not held, "undelivered staged jobs")
            need(len(result) + len(early) == 16, "incomplete batch")
            # This job went directly into the active set during prefill. The
            # regular admission list did not see it. Return its real result
            # to the worker in FIFO order.
            served = result[:7] + early + result[7:]
            need(
                len({id(j) for j in served}) == 16
                and all(
                    j.finished_ns and j.reason in ("length", "eos") for j in served
                ),
                "unserved or duplicate job",
            )
            return served

        return super().observe(engine, start, jobs, release, joins, batch)


def measure(model, bridge, tok, tasks, arm):
    events = []

    class OneWave(Cross):
        policy = (arm, events)

    before = plan.p.trace.probe._counts(bridge._engine)
    with patch.object(http, "Trace", OneWave):
        wave = http.wave(model, bridge, tok, tasks, 7, True)
    after = plan.p.trace.probe._counts(bridge._engine)
    wave["counts"] = {k: v - before[k] for k, v in after.items()}
    return wave, events
