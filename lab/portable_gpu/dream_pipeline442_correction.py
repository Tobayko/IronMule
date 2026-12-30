"""Account for the rejected output layout without admitting the failure.

The test harness exports two pre-activation banks. Verify the only allowed
index correction, all original worker records, the prospective permutation
digests and that the registered device treatments did not change.
"""

import base64
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_pipeline441 as cpu
from . import dream_warp435_receipts as old
from .dream_match import need

get = old.get
same = old.same
decode = old.prior._bound
FAILED = "a258b3f1e94a9c633b73e9f92f96958fea6c1c7972d4c15c72e85cc6c5fe0da5"
UPDATE = "4d88a07cd14bc1cb06cd8aabff9ed5c3a79b5cfa32ea8b705195687c14818f09"
BEFORE = "c322d397d252319d7caa88a84e414be012b08832912f40f343ab028ed4d1deeb"
WITNESS = "6a8b7e2991a8baa0056a9c7d06778ef54000f610be564fc86eddd0ec0ac0194b"
BAD = b"l<2 ? 0 : 512"
FIX = b"l<2 ? 512 : 0"


def corrected(early):
    need(
        type(early) is bytes and early.count(BAD) == 1 and FIX not in early,
        "wrong correction site",
    )
    return early.replace(BAD, FIX)


def bank_map():
    """The input bank is selected by bit three of a 16-row output tile."""
    hits = set()
    for block in range(8):
        for warp in range(8):
            for lane_group in range(8):
                for half in range(2):
                    row = 16 * warp + 8 * half + lane_group
                    source = 1 - (row // 8) % 2
                    word = 64 * block + (row // 16) * 8 + row % 8
                    output = (
                        64 * block + 8 * warp + lane_group + (512 if half == 0 else 0)
                    )
                    need(
                        source * 512 + word == output and output not in hits,
                        "bad bank address",
                    )
                    hits.add(output)
    need(hits == set(range(1024)), "missing preactivation")
    return len(hits)


def _identity(before, raw):
    changed = get(raw, "adjusted441")
    initial = before["locked440.json"]
    frozen = get(raw, "locked440")
    need(
        sha(raw["adjusted441.json"]) == UPDATE
        and changed["source"] == FAILED
        and sha(raw["correction441.md"]) == changed["descriptor"]
        and initial["t"] < changed["t"] < frozen["t"]
        and changed["stopped_before_device_compilation"] is True
        and changed["successful_projections"] == 0
        and changed["threshold_changed"] is False
        and sha(encode(initial) + b"\n") == changed["before"] == BEFORE,
        "unbound correction",
    )
    for k in (
        "begin440",
        "catalog440",
        "policy440",
        "steps440",
        "predicted441",
        "layout441",
    ):
        same(before[k + ".json"], get(raw, k))
    prior = before["source_witness.json"]
    probe = get(raw, "source_witness")
    first = before["staged440.json"]
    stage = get(raw, "staged440")
    need(
        sha(encode(prior) + b"\n") == WITNESS
        and sha(raw["source_witness.json"]) == changed["witness"]
        and sha(raw["staged440.json"]) == changed["stage"],
        "source witness",
    )
    same(prior | {"cpp": probe["cpp"]}, probe)
    origin = before["dream_pipeline441.cpp"].encode()
    current = material(Path(cpu.__file__).with_suffix(".cpp"))
    need(
        corrected(origin) == current and sha(current) == cpu.BODY == changed["code"],
        "changed host calculation",
    )
    shim = before["dream_pipeline441.py"].encode()
    need(
        shim.count(sha(origin).encode()) == 1
        and shim.replace(sha(origin).encode(), cpu.BODY.encode())
        == Path(cpu.__file__).read_bytes(),
        "changed lowering",
    )
    sources = dict(initial["sources"])
    replacement = {}
    for name in ("dream_pipeline441.cpp", "dream_pipeline441.py"):
        key = "lab/portable_gpu/" + name
        need(
            sha(before[name].encode()) == sources[key] == first["code"][key],
            "foreign first model",
        )
        replacement[key] = sha(material(Path(cpu.__file__).with_name(name)))
    same(first | {"code": first["code"] | replacement}, stage)
    replacement.update(
        {"staged440.json": changed["stage"], "source_witness.json": changed["witness"]}
    )
    same(initial | {"sources": sources | replacement, "t": frozen["t"]}, frozen)
    code = decode(base64.b64decode(before["cpp441.z"], validate=True))
    header = decode(base64.b64decode(before["header441.z"], validate=True))
    need(
        sha(code) == prior["cpp"]
        and sha(corrected(code)) == probe["cpp"]
        and sha(header) == probe["decl"] == prior["decl"]
        and b"1 - (r/8)%2" in code
        and b"(l < 2 ? 512 : 0)"
        in Path(cpu.__file__).with_name("dream_matrix415.cpp").read_bytes(),
        "not just a reversed index",
    )
    return prior, changed


def audit(raw):
    need(sha(raw["mismatch441.z"]) == FAILED, "unbound failed run")
    before = json.loads(decode(raw["mismatch441.z"]))
    old_witness, note = _identity(before, raw)
    plan = before["begin441.json"]
    build = before["built441.json"]
    spec = before["spent441.json"]
    pred = get(raw, "predicted441")
    jobs = old.Provenance.__new__(old.Provenance)
    jobs.monitors = {k[:-8]: v for k, v in before.items() if k.endswith(".monitor")}
    jobs.workers = set()
    jobs.elapsed = {}
    jobs.last = before["locked440.json"]["t"]
    names = list(cpu.gen.ARMS)
    oracle = get(raw, "expected414")
    steps = get(raw, "begin419b")["args"]
    same(
        plan,
        {
            "args": steps,
            "sources": old_witness["headers"],
            "program": old_witness["cpp"],
            "header": old_witness["decl"],
            "order": names,
            "oracle": sha(raw["expected414.json"]),
            "supervisor": sha(raw["direct251.py"]),
            "runner": sha(raw["host441.py"]),
            "lowering": sha(before["dream_pipeline441.py"].encode()),
            "simulation": True,
            "body": sha(before["dream_pipeline441.cpp"].encode()),
            "challenge": WITNESS,
        },
    )
    same(plan, {k: build[k] for k in plan})
    same(
        spec,
        {
            "image": build["binary"],
            "menu": oracle["vectors"],
            "expected": oracle["expect"],
            "expanded": old_witness["oracle"]["width16"],
            "order": names,
        },
    )
    assembly = decode(base64.b64decode(before["assembly441.z"], validate=True))
    need(
        b"__ubsan_handle" in assembly
        and all(b"Trace_" + k.encode() + b"E" in assembly for k in names),
        "missing first trial",
    )
    total = sum(
        jobs.accept(receipt, "lanes" + str(i), args)
        for i, (receipt, args) in enumerate(
            zip(build["stages"], steps[:3], strict=True)
        )
    )
    jobs.window(before["cc441.json"], total)
    new = {}
    first = []
    observed = 0
    for i, arm in enumerate(names):
        answer = before["answer441-" + arm + ".json"]
        width = cpu.gen.path(arm).local.width
        expected = pred["targets"][str(width)]
        need(
            expected["correct"]
            == old_witness["oracle"]["width" + str(width)]
            != expected["swapped"]
            and expected["length"] == old_witness["oracle"]["sizes"][int(width == 16)],
            "wrong reference",
        )
        same(
            [answer[k] for k in ("arm", "actual", "identical", "length")],
            [arm, expected["swapped"], False, expected["length"]],
        )
        elapsed = jobs.accept(
            answer["stage"], "lanes" + str(i + 3), steps[3] + [arm], expected["swapped"]
        )
        jobs.window(answer, elapsed)
        total += elapsed
        ahead = pred["t"] < answer["start"]
        observed += int(pred["t"] > answer["end"])
        if ahead:
            first.append(arm)
        need(width != 16 or ahead, "post-hoc second stripe")
        new[arm] = {
            "predicted_before_start": ahead,
            "correct": False,
            "halves_reversed": True,
        }
    same(
        get(raw, "layout441"),
        {"rows": new, "replacement_allowed": False, "successful_numerics": False},
    )
    need(
        jobs.last < note["t"]
        and set(jobs.elapsed) == set(jobs.monitors)
        and len(jobs.workers) == 17
        and observed == pred["observed"] == 7
        and len(first) == 6
        and "AssertionError" in before["checks441.err"],
        "missing failure or decision chronology",
    )
    return {
        "workers": 17,
        "elapsed_ns": total,
        "treatments": len(names),
        "accepted": 0,
        "prospective": first,
        "addresses_checked": bank_map(),
        "stage": "host_output_index",
        "device_builds": 0,
        "answer_reordered": False,
        "performance_evidence": False,
    }


def material(path):
    """Restore the single trailing empty line of the compiled V441 fixture.

    The packaged C++ source ends at the closing brace and a newline.
    The original host builder also consumed a final LF. Require the exact
    original bytes on reconstruction, including the original SHA-256.
    """
    data = path.read_bytes()
    if path.name == "dream_pipeline441.cpp":
        data += b"\n"
        need(sha(data) == cpu.BODY, "changed V441 fixture")
    return data
