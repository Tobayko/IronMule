"""Choose a measured scheduling intervention and solve for shared X addresses.

The effect is on machine-code layout. An earlier header cannot by itself
establish an improvement on a physical GPU.
"""

from dataclasses import dataclass
from itertools import product

from ._experience_store import encode, sha
from .expert_address import FACTORS
from .expert_transfer import require


@dataclass(frozen=True)
class Displacement:
    anchor: int
    even: int
    odd: int

    def __post_init__(self):
        require(
            all(
                type(i) is int and 0 <= i <= 2047 and i % 16 == 0
                for i in (self.anchor, self.even, self.odd)
            )
        )

    def legal(self, block, payload):
        require(
            type(block) is type(payload) is int
            and 0 < payload < block <= 512
            and block % 16 == payload % 16 == 0
        )
        # Keep the entire vector inside the even block, including its
        # last word. Only the instruction carries the offset to the odd block.
        return (
            self.anchor + block - payload <= block
            and self.anchor + self.even == payload
            and self.anchor + self.odd == block + payload
        )

    def packet(self, step, lane):
        require(
            self.legal(144, 16)
            and type(step) is type(lane) is int
            and 0 <= step < 8
            and 0 <= lane < 8
        )
        return (
            step // 2 * 288 + self.anchor + 16 * lane,
            self.even if step % 2 == 0 else self.odd,
        )

    def record(self):
        return [self.anchor, self.even, self.odd]


def solve(block=144, payload=16):
    Displacement(0, 0, 0).legal(block, payload)
    choices = range(0, block + payload + 1, 16)
    candidates = tuple(Displacement(*s) for s in product(choices, repeat=3))
    return len(candidates), tuple(
        item for item in candidates if item.legal(block, payload)
    )


def witness(program):
    require(type(program) is Displacement and program.legal(144, 16))
    references = set()
    counts = 0
    carries = 0
    for base, row, k, lane in product(
        (
            (1 << 32) - 16,
            (1 << 32) + 16,
            (3 << 32) - 576,
            (2 << 32) - 144,
            (4 << 32) - 432,
        ),
        range(64),
        range(8),
        range(8),
    ):
        parent, imm = program.packet(k, lane)
        anchor = base + row * 1152 + parent
        address = anchor + imm
        require(
            address == base + 144 * (8 * row + k) + 16 * (1 + lane)
            and address
            not in range(base + row * 1152 + 144 * k, base + row * 1152 + 144 * k + 16)
        )
        references.add((base, address))
        counts += 1
        carries += (address >> 32) != (anchor >> 32)
    require(len(references) == counts and carries > 0)
    return {"vectors": counts, "carry": carries, "record": program.record()}


def propose(data, expected):
    require(
        type(data) is dict
        and sha(encode(data) + b"\n") == expected
        and not any(
            data[k] for k in ("grant", "device", "service", "g2", "eligible", "winner")
        )
    )
    stats = data["matched"]
    controls = data["by_cell"]
    require(
        len(controls) == data["distinct"] == 64
        and all(t["label"]["veto"] for t in controls.values())
    )
    scores = {}
    for i, axis in enumerate(FACTORS):
        trial = stats[str(1 << i)]
        rows = trial["edges"]
        require(not trial["alias_edges"] and len(rows) == 32)
        repaired = lost = 0
        for edge in rows:
            before, after = (controls[k] for k in edge["matched"])
            crossing = tuple(r["label"]["lead"][1] >= 0 for r in (before, after))
            repaired += crossing == (False, True)
            lost += crossing == (True, False)
        scores[axis] = {
            "repaired": repaired,
            "lost": lost,
            "signed": trial["effects"]["pair_lead"]["sum"],
        }
    qualified = [
        i
        for i in range(len(FACTORS))
        if (
            scores[FACTORS[i]]["repaired"] > 0
            and scores[FACTORS[i]]["lost"] == 0
            and scores[FACTORS[i]]["signed"] > 0
        )
    ]
    if len(qualified) != 1 or FACTORS[qualified[0]] != "adjacent":
        return {"next": "pause", "scores": scores, "grant": False}
    group = str(1 << qualified[0])
    arms = sorted(k[1:] for k in controls if k.startswith(group))
    require(len(arms) == 8)
    principal = [k for k in arms if controls[group + k]["label"]["veto"] == ["opcode"]]
    require(
        len(principal) > 0
        and all("opcode" in controls[group + k]["label"]["veto"] for k in arms)
    )
    count, solutions = solve()
    return {
        "next": "share_adjacent_payload_addresses",
        "source": expected,
        "scores": scores,
        "anchor": group,
        "arms": arms,
        "principal": principal,
        "examined": count,
        "proposals": [witness(p) for p in solutions],
        "device": False,
        "service": False,
        "grant": False,
        "latency": None,
    }
