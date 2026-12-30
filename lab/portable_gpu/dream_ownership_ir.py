"""Create a bounded row-ownership experiment after failed CPU screens.

Each of the seven numerical inner loops belongs to the tested input-pair
family. The new intervention redistributes complete, disjoint rows. No
arithmetic reassociation, hidden serving choice or special-prompt dispatch.
"""

from dataclasses import asdict, dataclass
from itertools import product

from ironmule._experience_store import encode, sha

from . import dream_colpair_ir as paired
from .dream_match import need

prior = paired.prior
SHAPES = paired.SHAPES
WORDS = 8
BITS = 32


@dataclass(frozen=True)
class Program:
    favor_activation: bool
    coarse: bool
    pull: bool

    def __post_init__(self):
        need(all(type(v) is bool for v in asdict(self).values()), "bad ownership plan")

    @property
    def numerical(self):
        return paired.Program(self.favor_activation, True, False)

    @property
    def name(self):
        return "ro_" + sha(encode(["rows", asdict(self)]))[:16]

    @property
    def rows(self):
        return 64 if self.coarse else 16

    def count(self, m):
        need(
            type(m) is int and m in (2048, 4096) and m % self.rows == 0,
            "unsupported projection",
        )
        chunks = m // self.rows
        need(2 <= chunks <= BITS * WORDS and chunks % 2 == 0, "unsupported block count")
        return chunks

    def profile(self, n, k, m):
        return self.numerical.payload(n, k) | {
            "rows_per_chunk": self.rows,
            "chunks": self.count(m),
            "claims": self.count(m) if self.pull else 0,
            "guaranteed_per_worker": self.rows if self.pull else m // 2,
        }


def universe():
    return tuple(Program(*v) for v in product((False, True), repeat=3))


def signature(key):
    need(type(key) is Program and key in universe(), "unknown row owner")
    return int(key.name[3:11], 16)


def propose(clock_report, work_report, topology, partition, shortlist):
    """Treat ambiguous lag as a reason to run an intervention, never a diagnosis."""
    from . import dream_colpair386_memory as history

    for name, value in (("attest385.json", partition), ("attest381.json", shortlist)):
        need(
            sha(encode(value) + b"\n") == history.PINS[name],
            "unverified ownership evidence",
        )
    previous = paired.propose(clock_report, work_report, topology)
    chosen = partition["screens"]["380"]["chosen"]
    need(
        not partition["cause_confirmed"]
        and not partition["adopt"]
        and not shortlist["adopt"]
        and not shortlist["training_from_holdout"]
        and previous["action"] == "screen",
        "different study",
    )
    common = {
        "hardware": topology,
        "adopt": False,
        "gpu_transfer": None,
        "g2": False,
        "inputs": [
            *previous["inputs"],
            history.PINS["attest385.json"],
            history.PINS["attest381.json"],
        ],
        "opportunity": previous["opportunity"],
        "observed": chosen,
        "confirmed": False,
        "scope": "two_cpu_workers_q8_isolated",
    }
    if (
        shortlist["decision"] != "reject_and_pause"
        or not 0 < chosen["assigned_blocks"] <= chosen["losses"]
        or chosen["body_charge_blocks"] != 0
        or chosen["inconsistent_clocks"] != 0
        or chosen["won"] + chosen["losses"] != chosen["n"]
    ):
        return common | {
            "action": "pause",
            "reason": "insufficient_assignment_evidence",
        }
    plans = universe()
    need(len(set(map(signature, plans))) == 8, "ambiguous dispatch")
    return common | {
        "action": "screen",
        "mechanism": "fixed_interleave_vs_atomic_claims",
        "assumption": "other_observed_time_fixed",
        "shapes": [list(s) for s in SHAPES],
        "programs": [asdict(p) for p in plans],
        "signatures": [signature(p) for p in plans],
        "first_tile": [paired.codebook(p.numerical) for p in plans],
        "axis": ["favor_activation", "coarse", "pull"],
        "example_110": [[p.profile(110, k, m) for k, m, _ in SHAPES] for p in plans],
        "prices_are_measured": False,
    }
