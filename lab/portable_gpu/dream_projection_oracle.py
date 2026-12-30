"""Check every SM86 dispatch output against the host-projected scalar oracle.

The host supplied independent Q4_K gate/up pairs, never device GLU outputs.
Use the same pinned device epilogue for its approximate exponent and divide.
All checks precede timed work. This protocol grants no authority to deploy.
"""

from __future__ import annotations

from . import dream_intervention as plan
from . import dream_intervention_stage as stage

d, driver, source, need = plan.stock, plan.driver, plan.source, plan.need
EVIDENCE = "4615ffee9f41376b3def4b2ded5c7cf743976378b33072b395d4ba052cd683c4"
FULL = "90d6fa55a5dc905a9935678d42ee638f7aba69e8024554d68f02a273c0ce1a36"
PANELS = (
    "2faa3aa548d8471f92fffe49c4b1cbca93fb1894588526aa23e9bd357bd094f8",
    "4bb8c43a1d1a71bb119146ab9469105e8a4be19b0d6dd00ddb3f4463b9fd86df",
    "970928df7a7546470a79bd59744719b848b48085257ed770b2a924f60848d6f6",
    "21e236d4ac093e906b70dee8fe9bef6a0034a4c36ac589e67d36d383e2ab2b2a",
    "3349741600ca7cf1bc0c80d5f769b16bc796f34d5db271f2cf18ef9d6a7a01ab",
    "1c083c6f6830f6083581ae1c0fa927299bef827cab87bc1a43bc85f009a5792a",
    "89afe60eddbfe0837f187ccb3484a0eea2bcf8dc68be59bdc7c77c46297befb5",
    "410c25859a5a000c2377c4cf53a9b1be7ae72877629cc5a0c0f04e7a255e07c8",
    "110cd162d7f8432baf487203f00d88a6d1ad769654a588ce3b6c615c185fe9b8",
    "2b8f1a43ccc92596be9f7e92fb59fd7405067decf5bfbaca37cfbd901e1878af",
    "5764ba011ec9b44f156556b1ac64e3f70de43d29aaf98124c77f8a13a3ab58e7",
    "13cc025332c7906405e02273538dedf6493c41c81925c3b7d69077eab10383f2",
    "aa872a7a02a5fb66dd51349afccedaba9e6d02a2cf96c5fd96f48c4ba05b21c7",
    "ad6dc3e1d7b0a13dcc5c1da6e91a81c0f9f58cbbf71b167a8de57d84a8ea3d60",
    "7379cceb474bd73205844a9d1ceb7f4be6146210e4dc8fe2598563dba920ad43",
    "f0dea19f7fe5d8c96fdc9a0ddcac89b43a35fb9220dacc0fab94eed82e81f60e",
)
SIZE = sum(d.LENGTHS) * 8 * 4096
EXTRA = SIZE + (8 + 16) * 2048 + 6 * driver.RED
CALLS = sum((n + 1) // 2 for n in d.LENGTHS)
SCHEMA = "ironmule.expert-windows/2"


def chunks(i):
    """Cover 8 or 16 complete slots per call, within the original driver ABI."""
    need(type(i) is int and 0 <= i < len(PANELS), "unknown panel")
    offset = sum(d.LENGTHS[:i]) * 8 * 4096
    cols = d.LENGTHS[i] * 8
    for j in range(0, cols, 16):
        yield offset + j * 4096, min(16, cols - j)


def verify_bank(data, records):
    need(
        type(data) is bytes
        and len(data) == SIZE
        and d.digest(data) == FULL
        and len(records) == len(d.LENGTHS),
        "unbound host projections",
    )
    at = 0
    for n, digest, (_, witness, slots) in zip(d.LENGTHS, PANELS, records, strict=True):
        end = at + n * 8 * 4096
        pairs = data[at:end]
        need(
            d.digest(pairs) == digest
            and b"".join(pairs[4096 * j : 4096 * (j + 1)] for j in slots) == witness,
            "projection or scalar witness changed",
        )
        at = end
    need(at == SIZE, "incomplete pair bank")


def prepare(gpu, manifest, records):
    """Keep the original partial challenge and canaries as independent checks."""
    plan.verify(manifest)
    need(
        gpu.taken == manifest["allocated_bytes"]
        and gpu.taken + EXTRA <= driver.MAX_ALLOC
        and not gpu.launches,
        "unexpected resident set",
    )
    raw = source.read("projection.f32", FULL, SIZE)
    verify_bank(raw, records)
    base = gpu.allocation("projection", raw)
    out = {k: gpu.allocation(["epilogue", k], k * 2048) for k in (8, 16)}
    need(
        gpu.taken == manifest["allocated_bytes"] + EXTRA
        and base % 256 == 0
        and base > 0
        and base + SIZE <= 1 << 64,
        "unbound projection addresses",
    )
    rows = []
    cursor = 0
    for i in range(len(d.LENGTHS)):
        calls = []
        for offset, k in chunks(i):
            need(
                cursor == offset and k in out and offset + k * 4096 <= SIZE,
                "non-contiguous projection",
            )
            fn = gpu.build("oracle", k, (base + offset, out[k]))
            calls.append((fn, out[k], k * 2048))
            cursor += k * 4096
        rows.append(calls)
    need(cursor == SIZE and sum(map(len, rows)) == CALLS, "incomplete projection grid")
    return rows


def independent(gpu, calls, i, original, panel):
    """Compare every bit, including the sign of zero, with the routed warmup."""
    result = []
    for (fn, dst, size), (_, slots) in zip(calls, chunks(i), strict=True):
        need(size == slots * 2048, "wrong scalar output size")
        ns, data = gpu.run(fn, dst, size, timed=False)
        need(
            ns == 0 and type(data) is bytes and len(data) == size, "short scalar output"
        )
        result.append(data)
    expected = b"".join(result)
    source.finite(expected, d.LENGTHS[i] * 8 * 2048)
    source.compare(panel, original, expected)
    gpu.validate(False)
    return [i, PANELS[i], len(calls), d.digest(expected)]


def evaluate(gpu, rows, calls, record):
    """Perform the stock warmups and both orders with an extra pre-timing gate."""
    need(gpu.launches == 0 and len(rows) == len(calls) == len(d.LENGTHS), "bad start")
    warm, panels, checks = [], [], []
    record.update(step="untimed", panels=panels, projection=checks)
    gpu.validate(True)
    for i, (row, extra) in enumerate(zip(rows, calls, strict=True)):
        panel = {"i": i}
        panels.append(panel)
        actual = source.check_panel(gpu, row, panel)
        panel["position"] = "projection"
        checks.append(independent(gpu, extra, i, actual, panel))
        panel["position"] = "verified"
        warm.append(actual)
    need(
        len({p["warm"][0][1] for p in panels}) == len(d.LENGTHS)
        and gpu.launches == len(rows) * (len(d.ARMS) + 2) + CALLS,
        "unverified preflight",
    )
    gpu.validate(True)
    record["step"] = "timed"
    order = d.rank(range(len(rows)), "panels")
    record["order"] = order
    for i in order:
        source.timed_panel(gpu, rows[i], i, panels[i], warm[i])
    gpu.validate(True)
    need(gpu.launches == plan.LAUNCHES + CALLS, "incomplete device trial")
    record["step"] = "checked"
    stage.translate(record)


def confirm(doc):
    """The parent requires each full oracle hash to match its entire stock output."""
    need(
        doc["schema"] == SCHEMA
        and doc["projections"] == FULL
        and doc["host_proof"] == EVIDENCE
        and len(doc["panels"]) == len(PANELS),
        "wrong host reference",
    )
    expected = [
        [i, digest, (n + 1) // 2, plan.original.sha(p["warm"][0][1])]
        for i, (n, digest, p) in enumerate(
            zip(d.LENGTHS, PANELS, doc["panels"], strict=True)
        )
    ]
    need(d.encode(doc["projection"]) == d.encode(expected), "unverified scalar output")
