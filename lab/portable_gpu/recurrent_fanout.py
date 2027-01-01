"""One shared cold prefix across adjacent pairs in a disposable GGML context.

V98 copied one prefix per pair. Here a bounded partition of *already admitted*
pairs can compute the same input once for several pairs. No saved state crosses
a step. Test repeat vs share with the same cut, output rows and suffix calls.
No serving flag, cross-user cache or authorization to change generations.
"""

from __future__ import annotations

from dataclasses import dataclass

from ironmule.ggml_engine import GgmlEngine

from .recurrent_panel import require


@dataclass(frozen=True)
class Fanout:
    mode: str
    launch_rows: int
    copy_rows: int

    def __post_init__(self):
        require(self.mode in ("repeat", "share") and all(
            type(x) is int and 0 <= x <= 512 for x in (self.launch_rows, self.copy_rows)
        ), "fan-out prices")


def partition(groups, capacity, policy):
    """Maximize avoided prompt work less estimated launch and copy costs.

    Costs are expressed in prompt rows. Keep original pair boundaries. The
    repeated-prefix counterexperiment must fit in one physical call as well.
    Prefer fewer splits on ties. The result contains no IDs or token data.
    """
    require(type(capacity) is int and capacity > 0 and type(policy) is Fanout
            and 0 < sum(map(len, groups)) <= 16, "partition capacity")
    best = [(0, 0, ()) for _ in range(len(groups) + 1)]
    for i in reversed(range(len(groups))):
        best[i] = best[i + 1]
        first, job, _ = groups[i][0]
        limit = len(job.ids)
        common = limit - 2
        for j in range(i, len(groups)):
            group = groups[j]
            if (len(group) != 2 or any(
                keep or seq != first + 2 * (j - i) + col or len(item.ids) != limit
                or item.hardware_probe or item.tokens or item.reused or item.reason is not None
                or item.cancelled is not None and item.cancelled()
                for col, (seq, item, keep) in enumerate(group)
            )):
                break
            for _, item, _ in group:
                common = min(common, GgmlEngine._common(job.ids, item.ids))
            if common < 2:
                break
            width = (j - i + 1) * 2
            cut = min(common, capacity // width)
            saved = (cut - policy.copy_rows) * (width - 1) - policy.launch_rows
            if cut < 2 or saved <= 0:
                continue
            gain, count, rest = best[j + 1]
            score = (gain + saved, count - 1, ((i, j + 1, cut), *rest))
            if score[:2] > best[i][:2]:
                best[i] = score
    return best[0][2]


class FanoutEngine(GgmlEngine):
    """CPU study only. Any failure after a possible native copy retires the context."""

    def __init__(self, *args, fanout=None, **kwargs):
        require(fanout is None or type(fanout) is Fanout, "fan-out mode")
        self.fanout = fanout
        self.fanout_failed = False
        self.events = []
        super().__init__(*args, **kwargs)

    def run(self, jobs, admit=None):
        require(not self.fanout_failed, "retired worker")
        self.events.clear()
        if self.fanout is None:
            return super().run(jobs, admit)
        require(not self.gpu_layers and self.recurrent and self.prefill_batch
                and not self.prefill_batch_long and not self._kept
                and self.settings.get("kv_unified") is False
                and not self.shared and self.pool is None and not self.speculate
                and not self.prefix_reuse and not self.pack and self.seqs <= 16
                and callable(getattr(self.L, "llama_memory_seq_cp", None)), "fan-out execution mode")
        try:
            return super().run(jobs, admit)
        except BaseException:
            self.fanout_failed = True
            raise

    def _prefill_groups(self, fresh):
        groups = list(super()._prefill_groups(fresh))
        if self.fanout is None:
            yield from groups
            return
        max_rows = min(self.seq_ctx, self.admission_ubatch, self.L.llama_n_ubatch(self.ctx))
        begin = 0
        for left, right, cut in partition(groups, max_rows, self.fanout):
            yield from groups[begin:left]
            members = [r for pair in groups[left:right] for r in pair]
            if any(j.cancelled is not None and j.cancelled() for _, j, _ in members):
                yield from groups[left:right]
            else:
                self._prefix(members, cut)
                for pair in groups[left:right]:
                    yield [(seq, job, cut) for seq, job, _ in pair]
            begin = right
        yield from groups[begin:]

    def _prefix(self, members, cut):
        source, first, _ = members[0]
        slots = [s for s, _, _ in members]
        width = len(slots)
        prefix = first.ids[:cut]
        lib = self.L

        def positions():
            return [lib.llama_memory_seq_pos_max(self.memory, seq) for seq in slots]

        require(2 <= width <= self.seqs and 0 <= source <= self.seqs - width
                and slots == list(range(source, source + width))
                and not set(slots).intersection(self._free)
                and positions() == [-1] * width
                and all(not keep and 2 <= cut <= len(job.ids) - 2 and job.ids[:cut] == prefix
                        and not job.tokens and not job.hardware_probe for _, job, keep in members),
                "cold prefix identity")
        share = self.fanout.mode == "share"
        physical = slots[:1] if share else slots
        rows = [(token, pos, seq, False) for seq in physical for pos, token in enumerate(prefix)]
        require(not self._decode(rows), "unexpected prefix logits")
        expected = [cut - 1] + ([-1] if share else [cut - 1]) * (width - 1)
        require(positions() == expected, "native prefix position")
        if share:
            for dest in slots[1:]:
                # Split KV permits only a full-buffer copy. Its data transfer
                # is deferred until the next decode, inside the timed run.
                lib.llama_memory_seq_cp(self.memory, source, dest, 0, -1)
        require(positions() == [cut - 1] * width, "missing prefix state")
        self.events.append({
            "source": source, "width": width, "prefix": cut, "prompt": len(first.ids),
            "copies": width - len(physical), "saved_rows": cut * (width - len(physical)),
        })
