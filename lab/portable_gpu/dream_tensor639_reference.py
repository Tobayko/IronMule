"""Check that restored CPU targets are exactly the earlier fused reference.

Reconstruction after cache retirement is not a second set of observations.
The commitments allow independent audit without disclosing model operands.
"""

from ironmule._experience_store import encode, sha

from . import dream_coverage595_numerics as direct
from .dream_match import need
from .dream_pairs494_counters import get, same

PREVIOUS = {
    "accepted571.json": "1544258b4c40e027a28ee95e4ea0306623fbb18862775905cde3fe8727174306",
    "maps571.json": "91ce496b89a2ab54eaee3bed7fbe5ad9c04bc08dff8f757c8bb91a01012cc93e",
    "source571.json": "476219cc6b13c1b879b5199426682ed553d504e54c4765a34abc442646fd8115",
    "before592.json": "ec4bfa5982abb4f56dde07d25857a3bd227f61c27da6d73fbf73f39968aa0666",
    "before593.json": "6503d05cebbc55d64b13d346be53453fd40ad6afde60496adc42463bdeb5e74c",
    "reference592.json": "55dc63fa5db8df609cd42a39093e06f5d29202856192e1f6699455c3e293107d",
    "layer592-0.json": "22f17660d1dd8d87ea133e77aa0dc249a1bdc8df74ac275f8f32e8dc8056a7ac",
    "layer592-1.json": "014fa9cc5cf55e5dca2557e2f0c98eb138e6b7896ad264c97df77e034375fad1",
    "layer592-2.json": "7e9112d68f0fa68a559559a539f54ab4a391261a8c00594f7a4ca6dcd67c4674",
    "bound591.json": "0c5156c1a7c0ebe6ce6958293c5db8b95c7d0c8fc5dc22c2e92d1beeef5cdce0",
    "lesson590.json": "e2ef77c9ab7d67ee5fa91a965288dac5bc1f16f3038000578d9b910164fd5f88",
    "census588.json": "64606ea8cab26aabcaa0fd19f3e98ffa5cfc39dd831f8b3e2f1bb7b793423006",
    "success572.json": "1ef2147ee90437279a4df710106a965777e74d59c8e099300d0ffd2555dbdc45",
    "witness595.json": "6968715a93b6b2eda993ba9df0cabf684a5933778fa93ede5decc5df507ccccf",
}
SEED = "7a5304d70858f75416dba563a8aed0b970414431494ffc9a19d1ef2998caabbd"
RESTORED = (
    "start638.json",
    "reference638.json",
    "layer638-0.json",
    "layer638-1.json",
    "layer638-2.json",
)


def original(raw):
    need(
        all(k in raw and sha(raw[k]) == v for k, v in PREVIOUS.items()),
        "replaced reference inputs",
    )
    counts = direct.distribution(raw)
    layout = get(raw, "bound591")
    panels = get(raw, "census588")["panels"][1]
    proofs, earlier = direct.verify(raw, counts, layout, panels)
    old = get(raw, "witness595")["observed"]
    need(
        old["assignments"] == earlier["assignments"]
        and old["words"] == earlier["words"] == 87220224
        and old["layers"] == len(counts) == 159
        and old["device"] is False,
        "different earlier scope",
    )
    return counts, panels, proofs, earlier


def verify(raw):
    counts, panels, proofs, earlier = original(raw)
    need(sha(raw["start638.json"]) == SEED, "replaced recovery plan")
    plan = get(raw, "start638")
    subjects = [proofs[i % 3]["inputs"][i // 3] for i in range(len(counts))]
    same(
        plan,
        dict(
            pins=plan["pins"],
            reference=earlier["oracle"],
            rules=sha(encode(get(raw, "before592"))),
            proofs=[sha(encode(p)) for p in proofs],
            heldout=sha(encode(subjects)),
            projection="0b6c6ef59d06d3185d385859144046c353bd61a7913b2d634986ae2197b6ecad",
            size=28392 * 4096,
            **direct.SHADOW,
        ),
    )
    need(
        all(k in raw and sha(raw[k]) == v for k, v in plan["pins"].items()),
        "replaced reconstruction source",
    )
    doc = get(raw, "reference638")
    start, end = doc["start"], doc["end"]
    need(
        type(start) is int
        and type(end) is int
        and earlier["end"] < start < end < start + 3600_000_000_000
        and type(doc["progress"]) is list
        and len(doc["progress"]) == 3,
        "invalid recovery interval",
    )
    pieces = []
    for i, expected in enumerate(proofs):
        part = get(raw, "layer638-" + str(i))
        need(
            set(part) == {"layer", "started", "elapsed", "cpu_ns", "peak_kib", "proof"}
            and all(
                type(part[k]) is int and part[k] > 0
                for k in ("started", "elapsed", "cpu_ns", "peak_kib")
            )
            and type(part["layer"]) is int
            and part["layer"] == i
            and start < part["started"] < part["started"] + part["elapsed"] <= end
            and part["cpu_ns"] <= 3005_000_000_000
            and part["peak_kib"] <= 4 << 20,
            "unverified layer recovery",
        )
        same(part["proof"], expected)
        hits = direct.proof(part["proof"], i, counts, panels)
        direct.progress(hits, doc["progress"][i], part["elapsed"])
        pieces.append(part)
    same(
        doc,
        dict(
            seed=sha(encode(plan)),
            start=start,
            end=end,
            wall_ns=end - start,
            progress=doc["progress"],
            receipts=[sha(encode(p)) for p in pieces],
            cpu_ns=sum(p["cpu_ns"] for p in pieces),
            fused_words=earlier["words"],
            source=earlier["oracle"],
            **direct.SHADOW,
        ),
    )
    return (
        counts,
        panels,
        proofs,
        dict(
            source=earlier["oracle"],
            reference=sha(encode(doc)),
            end=end,
            words=earlier["words"],
            assignments=earlier["assignments"],
            outputs=[p["direct"] for p in proofs],
            wall_ns=end - start,
            cpu_ns=doc["cpu_ns"],
            peak_kib_per_worker=[p["peak_kib"] for p in pieces],
            records_added=0,
            **direct.SHADOW,
        ),
    )
