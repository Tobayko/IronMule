"""Bounded prompt lookup for isolated hybrid GGML studies.

Only the target's own greedy predictions may leave a step. A snapshot belongs
to the *last native microbatch* of one stream. Keep each verification rectangle
inside a single microbatch and consume all rollbacks before emitting anything.
Ordinary contexts keep their original, snapshot-free implementation.
"""

from __future__ import annotations

from dataclasses import dataclass

from .speculation import NgramIndex, accept


@dataclass(frozen=True)
class RecurrentPlan:
    """Explicit experimental settings. No product or environment switch."""

    depth: int
    width: int
    match: int = 4
    anchored: bool = False

    def __post_init__(self):
        if not (type(self.depth) is int and 1 <= self.depth <= 4
                and type(self.width) is int and 1 <= self.width <= 16
                and type(self.match) is int and 3 <= self.match <= 12 and type(self.anchored) is bool):
            raise ValueError("invalid recurrent verification plan")


class PromptCursor:
    """Follow a unique span of this request's input while its actual output agrees.

    A short suffix can occur in many places. A confirmed continuation keeps
    its source even if the same suffix appears later in the prompt. After a
    divergence, demand a unique match again. The cursor belongs to one job.
    """

    def __init__(self, ids, match):
        self.source = tuple(ids)
        self.match = match
        self.end = self.seen = 0
        self.positions = self._unique(match)
        self.longer = None

    def _unique(self, width):
        index = {}
        for i in range(width, len(self.source)):
            key = self.source[i - width:i]
            index[key] = i if key not in index else 0
        return index

    def offer(self, tokens, depth):
        n = len(tokens)
        if n < self.match or n < self.seen:
            return []
        if self.end:
            following = self.end + n - self.seen
            if (following < len(self.source)
                    and self.source[self.end:following] == tuple(tokens[self.seen:])):
                self.end, self.seen = following, n
                return list(self.source[following:following + depth])
            self.end = 0
        end = self.positions.get(tuple(tokens[-self.match:]))
        if end == 0 and n >= 2 * self.match:
            # Check at most one longer key on a collision. Repetitive
            # contexts with no unique continuation take an ordinary step.
            if self.longer is None:
                self.longer = self._unique(2 * self.match)
            end = self.longer.get(tuple(tokens[-2 * self.match:]))
        if not end:
            return []
        self.end, self.seen = end, n
        return list(self.source[end:end + depth])


class RecurrentVerifier:
    def __init__(self, plan, engine, params, seqs, unified):
        if (type(plan) is not RecurrentPlan or not engine.recurrent or engine.speculate or engine.shared
                or engine.prefix_reuse or engine.pack or unified or not plan.width <= seqs <= 16
                or not hasattr(params, "n_rs_seq") or not all(callable(getattr(engine.L, name, None)) for name in (
                    "llama_n_rs_seq", "llama_n_ubatch", "llama_memory_seq_pos_max", "llama_memory_seq_rm"))):
            raise ValueError("recurrent verification needs independent native snapshot streams")
        params.n_rs_seq = plan.depth
        self.plan = plan
        self.limit = 0
        self.failed = False
        self.steps = self.proposed = self.accepted = self.rollbacks = self.paused = 0
        self._blocked = set()
        self._cursors = {}

    def bind(self, engine):
        capacity = engine.L.llama_n_rs_seq(engine.ctx)
        physical = engine.L.llama_n_ubatch(engine.ctx)
        if (type(capacity) is not int or capacity != self.plan.depth
                or type(physical) is not int or physical < 2):
            raise ValueError("native recurrent snapshot configuration differs")
        self.limit = min(physical, engine.max_rows, engine.seq_ctx, engine.batch_cap)
        if self.limit < 2:
            raise ValueError("no room for recurrent verification")

    def begin(self, engine):
        if (self.failed or not self.limit or engine.policy is not None or engine.drafter is not None
                or engine.collective is not None or engine.pool is not None or engine.pad_to
                or engine.settings.get("kv_unified") is not False):
            raise RuntimeError("unavailable recurrent verification context")
        self._blocked.clear()
        self._cursors.clear()

    def discard(self):
        self._cursors.clear()
        self._blocked.clear()

    def offer(self, engine, order, active):
        """One same-length rectangle or a plain step for everyone. Never wait."""
        width = len(order)
        if not width or width > self.plan.width or order[-1] - order[0] + 1 != width:
            return None
        depth = min(self.plan.depth, self.limit // width - 1)
        if depth <= 0:
            return None
        rows = []
        for seq in order:
            job = active[seq]
            if (job.hardware_probe or id(job) in self._blocked or not job.tokens
                    or job.cancelled is not None and job.cancelled()):
                return None
            # Keep space for the correction token. Only this request's own
            # accepted history is indexed. No answer from another slot is used.
            depth = min(depth, job.limit - len(job.tokens) - 1, engine.seq_ctx - len(job.ids) - len(job.tokens))
            if depth <= 0:
                return None
            n = self.plan.match
            if self.plan.anchored:
                if len(job.tokens) < n:
                    return None
                if id(job) not in self._cursors:
                    self._cursors[id(job)] = PromptCursor(job.ids, n)
                draft = self._cursors[id(job)].offer(job.tokens, depth)
            else:
                if (type(job.context) is not NgramIndex or job.context.min_ngram != n
                        or job.context.max_ngram != n):
                    job.context = NgramIndex(job.ids, min_ngram=n, max_ngram=n)
                job.context.follow(job.tokens)
                draft, _ = job.context.draft(depth)
            if not draft:
                return None
            # A matching turn marker would hide all later predictions from
            # the reviewer. Leave every stop token to the target alone.
            for offset, token in enumerate(draft):
                if engine.eog(token):
                    depth = offset
                    break
            if not depth:
                return None
            depth = min(depth, len(draft))
            rows.append(draft)
        return [row[:depth] for row in rows]

    def settle(self, engine, order, active, drafts, picks):
        """Prove and restore every member before the delivery loop sees a token."""
        try:
            return self._settle(engine, order, active, drafts, picks)
        except BaseException:
            self.failed = True
            raise

    def _settle(self, engine, order, active, drafts, picks):
        k = len(drafts[0])
        if (self.failed or not 1 <= k <= self.plan.depth or len(order) != len(drafts)
                or len(picks) != len(order) * (k + 1) or len(picks) > self.limit
                or any(len(row) != k for row in drafts)
                or any(type(t) is not int or not 0 <= t < engine.n_vocab for t in picks)):
            raise RuntimeError("invalid recurrent verification result")
        results = []
        positions = engine.L.llama_memory_seq_pos_max
        for index, (seq, draft) in enumerate(zip(order, drafts, strict=True)):
            job = active[seq]
            pos = len(job.ids) + len(job.tokens) - 1
            if positions(engine.memory, seq) != pos + k:
                raise RuntimeError("unexpected recurrent verification position")
            at = index * (k + 1)
            new = accept(draft, picks[at:at + k + 1])
            results.append(new)
            if len(new) <= k:
                # The last accepted output is the next input. Its position
                # must be empty. A second partial rewind would be invalid.
                first_rejected = pos + len(new)
                if (not engine.L.llama_memory_seq_rm(engine.memory, seq, first_rejected, -1)
                        or positions(engine.memory, seq) != first_rejected - 1):
                    raise RuntimeError("could not restore recurrent verification state")
                self.rollbacks += 1
                if len(new) == 1:
                    self._blocked.add(id(job))
                    self.paused += 1
        self.steps += 1
        self.proposed += len(order) * k
        self.accepted += sum(len(row) - 1 for row in results)
        return results
