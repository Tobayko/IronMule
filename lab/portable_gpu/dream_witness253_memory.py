"""Signed observer diagnostics. No turn may transform these records into timing labels."""

import re
import zlib
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import cuda_check
from . import dream_chain249_memory as prior
from . import dream_observe208_memory as observed
from . import dream_packet214_worker as supervisor
from . import dream_witness250 as emitter
from . import dream_witness251 as cut
from . import dream_witness252_cases as fixtures
from .dream_match import need

p = prior.p
source = prior.source
receipt = prior.receipt
verify_archives = prior.verify_archives
EXTERNAL = prior.EXTERNAL
PARENT = "41d2048c56a62f9f9caa70b4bebec3df8db8860f00e3a9e19684dc491ebd10b0"
INPUTS = {
    k: (prior.PINS | prior.INPUTS)[k]
    for k in (
        "ranks201.bin",
        "source201.json",
        "directory.bin",
        "reference.json",
        "inventory230.json",
        "profile189.json",
        "device173.json",
        "ggml-license.txt",
        "panels246.json",
        "expected248.json",
        "audit247.json",
    )
}
PINS = {
    "lesson249.json": "692c13ffec5f103aeea815ff0cd40feb8493b43a7dad4caabaa11ea2eb0a2477",
    "pre250.md": "78d760efa15125dc98aff7b67d44787940d201eee2db84128393006dcbbf60be",
    "cuda206.json": "9062cb13991668343f6bfd8b72ba0d5b197304b83580dd9515f7a97a4a8bd959",
    "stock250.z": "55f8df5df01cdaa08c2e3767e4d26efb0e7725eabb92cc01401fa96286cbc52b",
    "assembly250.z": "8623fbffee3c9a81222e234526aa861bb03130585fde718c0d61fcb31daa31ab",
    "device250.z": "7badb3d24ba7231f9743ae664709e4a757e14a29e2ae501818f819b96d2bf0d1",
    "commands250.json": "a129131e4d0a9fe945b3e6d680662cf8af499c7df7a4c205d2fb9f243c62cd81",
    "cuda250.json": "292959bd55200d12946f1446e156ab1940b34a22b2138e7a5b8b1fc014434454",
    "early250.json": "f84674ebd989d4178d4b895fee942ecdc533633326661435b9a7a07250cf2802",
    "monitors251.json": "c212027910e6cd0143a47da79e719ef38ceae86d2c6dbbfdff36dd3723f5a6f8",
    "begin251.json": "05ff22b2b2d025615dfff1ee6d4357bb13a464ed120fa7d5991b4b20cfeeb93b",
    "built251.json": "b3544c87600a8ca4db4bcb6c919d438c5d80743b45496a026ccbe358d71cfe11",
    "expected251.json": "492f5bfd7546369143403bfa5f9b26a5a2951279e8db906e9c36c7ae916ba7ee",
    "measured251.json": "9eb85f99f25e1110d409f40f8e51ce4525d0045e05653829c8cb6c15c6c339ef",
    "spent251.json": "e18ef7973cff592d517c71919f65b609a137526dc9a8aa68af1e737d3352d4b8",
    "simulation252.json": "efc7aaf85ee0c1250342dd777f9c00fef5040727755a990202977d2c0f183c1c",
    "direct251.py": "ea4ae8d9ac82ff6a369a4abd94abb4069a38508fe0f20fa81e37ea87fe059f98",
    "weights250.sha": "9e0c9fd5d02fb54ddd30e88599fb191fc2d2c4ac6431ac4c53cb326a277388c6",
}
OTHER = prior.OTHER | {
    "lab/portable_gpu/dream_witness250.cuh": "5a5dd5e3a9a44a8d69e6f2b99d1aaf86d7de5859c82a600c29dc0acabe762878",
    "lab/portable_gpu/dream_witness250.py": "24318f7db961aa138dfa34576804fa20d7a3039f04ff66275c5ba393d7e40092",
    "lab/portable_gpu/dream_witness250_host.cpp": "e73325c6c08a208047053c31bb9dfe5d26adacd70eab9b6958a20f68ba918cd2",
    "lab/portable_gpu/dream_witness251.py": "d81fb210145e4b857a4445511a277f709293a8ba00195dc523c3cb70a2442d6a",
    "lab/portable_gpu/dream_witness252.py": "f67a8c06599bfed668f29a92e6a2e10df32f2f90959ce22366ce77ef1ecfa3eb",
    "lab/portable_gpu/dream_witness252_cases.py": "5412043a5c1aee679b7f6674433463879d4ae974d24778e7371e58f0d63ad30d",
    "tests/engine/test_dream_witness250.py": "aface6d6e241f07dbaea16b69f3d55f2365dd6ab9404bc2f1c402aba8947da99",
    "lab/portable_gpu/dream_dual181.cuh": "a6745609278467af74e85049f8791f30544bf857f799966091e4d313a1a9a82c",
    "lab/portable_gpu/dream_observe206.cuh": "c369e3122f36726a46a61971d5aeecd3d1970f8f2f51577d9d773bf100e11dc8",
}


def read(folder):
    return {k: source.pinned(folder / k, d) for k, d in (PINS | INPUTS).items()}


def digest(row):
    return sha(encode(row) + b"\n")


def reconcile(raw):
    need({k: sha(v) for k, v in raw.items()} == PINS | INPUTS, "unbound study")
    need(
        all(
            sha((Path(__file__).parents[2] / name).read_bytes()) == digest
            for name, digest in OTHER.items()
        ),
        "changed supporting source",
    )

    def parse(name):
        return source.PARSE(raw[name + ".json"])

    parent = parse("lesson249")
    need(
        sha(encode(parent)) == PARENT
        and parent["trial"] == INPUTS["audit247.json"]
        and parent["next"] == "pause"
        and not any(parent[k] for k in p.plan.DENY),
        "different previous result",
    )
    stock = source.PARSE(zlib.decompress(raw["stock250.z"]))
    units = emitter.generate(*(s.encode() for s in stock), emitter.HEADER.read_bytes())
    cuda = parse("cuda250")
    old = parse("cuda206")
    early = parse("early250")
    need(
        early["rejected_compiler_status"] == ["stage 0 [0] 0 0", "stage 1 [-9] 0 0"]
        and not early["accepted"]
        and not early["monitor"]
        and "namespace failed" in early["stderr"],
        "early build failures missing",
    )
    program = parse("commands250")
    commands = {
        k: [[a.replace("mmq", k) for a in step] for step in program] for k in units
    }
    need(
        len(program) == 8
        and cuda["producer_build"]
        == PINS["cuda206.json"]
        == observed.PINS["cuda206.json"]
        and cuda["header"] == emitter.PIN
        and not cuda["graph_enabled"]
        and not cuda["device_execution"]
        and cuda["slots"] == list(range(78))
        and cuda["inputs"] == {k: sha(v) for k, v in units.items()}
        and cuda["inputs"]["topk-moe"] == old["inputs"]["topk-moe"]
        and all(
            cuda[k] == old[k] for k in ("commands", "headers", "source", "toolchain")
        )
        and sha(encode(commands)) == cuda["commands"]
        and all(
            cuda["artifacts"][k] == old["artifacts"][k]
            for k in ("topk-moe/unit.o", "topk-moe/topk-moe.sm_86.cubin")
        )
        and all(
            any(s.startswith("T " + name) for s in cuda["symbols"])
            for name in ("ironmule250_begin", "ironmule250_end", "im206_producer(")
        ),
        "changed observer build",
    )
    ptx = zlib.decompress(raw["assembly250.z"])
    cubin = zlib.decompress(raw["device250.z"])
    cuda_check._check_ptx(ptx, 86)
    cuda_check._check_cubin(cubin, 86)
    need(
        sha(cubin)
        == cuda["artifacts"]["mmq/mmq.sm_86.cubin"]
        != old["artifacts"]["mmq/mmq.sm_86.cubin"],
        "different image",
    )
    kernels = re.findall(
        r"\.visible \.entry (_Z14im181_snapshotILi(\d+)E[^\n]+)\n(.*?)\n}",
        ptx.decode(),
        re.DOTALL,
    )
    need(sorted(int(i) for _, i, _ in kernels) == list(range(78)), "missing snapshot")
    for sym, number, body in kernels:
        i = int(number)
        need(
            sym[:-1].encode() in cubin
            and body.count(str(0x494D00FA))
            == body.count(str(0x5A000000 + 65536 * i))
            == int(i < 8)
            and "st.global" in body,
            "unexpected writer",
        )
    begin = parse("begin251")
    built = parse("built251")
    expected = parse("expected251")
    end = parse("measured251")
    need(
        begin["source"] == OTHER["lab/portable_gpu/dream_witness250_host.cpp"]
        and begin["header"] == emitter.PIN
        and begin["oracle"] == PINS["expected251.json"]
        and begin["supervisor"] == PINS["direct251.py"]
        and "-fsanitize=undefined,bounds" in begin["args"][0]
        and "-fno-sanitize-recover=all" in begin["args"][0]
        and all(built[k] == v for k, v in begin.items())
        and parse("spent251")
        == {
            "image": built["binary"],
            "menu": expected["menu"],
            "expected": expected["pages"],
        }
        and end["actual"] == end["stage"]["stdout"] == expected["pages"]
        and end["length"] == expected["bytes"] == cut.EXTRA * 4
        and expected["count"] == 4
        and sha(raw["weights250.sha"]) == cut.CATALOG,
        "host oracle mismatch",
    )
    monitors = parse("monitors251")
    stages = cuda["stages"] + built["stages"] + [end["stage"]]
    need(len(monitors) == len(stages) == 15 and len(cuda["stages"]) == 11, "lost stage")
    for i, stage in enumerate(stages):
        name = "guard" + str(i) if i < 11 else "cpu" + str(i - 11)
        status = monitors[name + ".monitor"].encode()
        supervisor.validate(status, stage["status"], stage["children"])
        need(
            stage["tag"] == name
            and stage["monitor"] == sha(status)
            and stage["stderr"] == sha(b"")
            and stage["elapsed_ns"] > 0
            and (i < 11 or stage["argv"] == sha(encode(begin["args"][i - 11]))),
            "unclean compiler or worker",
        )
    rehearsal = parse("simulation252")
    result = rehearsal["verified"]
    need(
        rehearsal["simulation"]
        and len(set(rehearsal["checks"])) == 20
        and result["witness"] == expected["reports"][0]
        and not result["performance_evidence"]
        and not result["device_execution_attested"]
        and not result["service_qualified"]
        and not result["training_labels"]
        and result["orders"] == [["A", "B", "AA"], ["B", "A", "AA"]],
        "incomplete negative controls",
    )
    return parent, cuda, expected, end, rehearsal


def private_check(model, folder, raw, profile):
    """Rebuild the four controls. Raw buffers never appear in the report."""
    _, _, expected, _, rehearsal = reconcile(raw)
    book = cut.catalog(model, raw["directory.bin"])
    need(book == raw["weights250.sha"], "model mismatch")
    cases = fixtures.cases(model, folder, raw)
    pages = [c.reference(c.key) for c in cases]
    need(
        sha(b"".join(c.menu() for c in cases)) == expected["menu"]
        and sha(b"".join(pages)) == expected["pages"]
        and [
            cut.private_pages(v, c.key, c.route, c.n, c.picks, book)
            for c, v in zip(cases, pages, strict=True)
        ]
        == expected["reports"],
        "different private reconstruction",
    )
    need(
        fixtures.exercise(profile, raw["reference.json"], cases[0], book) == rehearsal,
        "different simulation",
    )


def diagnose(reports):
    parent, cuda, expected, end, simulation = reports
    need(
        [(v["n"], v["expert"], v["route"]) for v in expected["reports"]]
        == [
            (110, 205, [1, 13, 2]),
            (52, 205, [1, 7, 1]),
            (2, 95, [0, 1, 7]),
            (2, 137, [3, 1, 7]),
        ],
        "different control sample",
    )
    return {
        "prior": PARENT,
        "identity": sha(encode(INPUTS)),
        "trial": PINS["measured251.json"],
        "level": "offline_sm86_build_and_isolated_host_transport_with_simulated_session",
        "hypothesis": "a_shared_capture_can_bind_one_route_across_read_only_operands_and_projected_outputs",
        "observation": "four_host_payloads_exact_and_twenty_negative_checks_rejected",
        "linked_object": cuda["artifacts"]["pair.o"],
        "physical_bytes": end["length"],
        "process_ns": end["stage"]["elapsed_ns"],
        "cases": expected["reports"],
        "refused": simulation["checks"],
        "rejected_builds": 2,
        "models": "private_four_block_excerpt_and_previous_cpu_fixtures",
        "forecast_rejected": parent["forecast_rejected"],
        "skip": [
            *parent["skip"],
            "infer_device_arithmetic_or_speed_from_post_dispatch_operands",
        ],
        "unresolved": parent["unresolved"],
        "model_answers": None,
        "device_pairs": None,
        "isolated_only": True,
        "metric_deltas": None,
        "training_labels": 0,
        "cause_confirmed": False,
        "measurement_qualified": False,
        "device_execution": False,
        "advisory_only": True,
        "max_proposals": 0,
        "next": "pause",
        "usd": 0,
        "required": "verify_live_eligibility_and_independent_cost_bounds_before_any_device_transfer",
        **p.plan.DENY,
    }


def remember(store, folder):
    raw = read(folder)
    summary = diagnose(reconcile(raw))
    scope = p.scope(
        "witness253_memory",
        "witness250",
        "witness251",
        "witness252",
        "witness252_cases",
        "observe206",
        "observe207",
        "observe208_memory",
        "collect207",
        "dual181",
        "dual182",
        "dual183",
        "framing194",
        "mirror207",
        "case194",
        "vectors182",
        "sim183",
        "chain249_memory",
        "chain246",
        "chain247",
        "chain248",
        "chain249",
        "glu245_memory",
        "route_data",
        "route_host",
        "glu242",
        "glu243",
        "glu244",
        "glu245",
        "full241_memory",
        "store185",
        "full238",
        "full239",
        "full240",
        "mma237_memory",
        "mma234",
        "mma235",
        "mma236",
        "ds233_memory",
        "reuse173",
        "reuse174",
        "shape121",
        "ds230",
        "ds231",
        "ds232",
        "quant229_memory",
        "position189",
        "position192_memory",
        "dual183",
        "quant226",
        "quant227",
        "quant228",
        "exact225_memory",
        "round221_memory",
        "exact222",
        "exact223",
        "exact224",
        "exact224_terms",
        "exact224_support",
        "round221",
        "drift220_memory",
        "drift217",
        "drift218",
        "drift219",
        "worker160",
        "stream172_memory",
        "origin212_memory",
        "packet213",
        "packet213_build",
        "packet214",
        "packet214_worker",
        "packet215",
        "packet216_memory",
        "stream169",
        "stream170",
        "stream171",
        "ggml161_build",
        "ggml162",
        "support201",
        "reap115",
        "inner105_sandbox",
    )
    scope.update(OTHER)
    with p.locked(store) as db:
        parent = p.plan.record(db, "chain249_lesson")
        proof = p.plan.record(db, "chain249_evidence")
        need(
            parent
            and proof
            and parent["dependencies"][0] == proof["id"]
            and sha(encode(parent["payload"])) == PARENT
            and proof["payload"]["pins"] == prior.PINS
            and all(db.read_artifact(proof["id"], k) == raw[k] for k in INPUTS),
            "missing previous study",
        )
        tip = parent
        for key in ("witness253_evidence", "witness253_lesson"):
            tip = p.plan.record(db, key) or tip
        need(list(db.entries())[-1]["id"] == tip["id"], "stale trial")
        links = [parent["id"], proof["id"]]
        evidence = p.plan.save(
            db,
            "witness253_evidence",
            scope,
            {"pins": PINS, "inputs": INPUTS, **p.plan.DENY},
            links,
            raw,
        )
        p.plan.save(db, "witness253_lesson", scope, summary, [evidence, *links])
    return summary


def next_probe(store, folder, identity, digest):
    need(
        digest == PINS["measured251.json"] and encode(identity) == encode(INPUTS),
        "foreign experiment",
    )
    tip = remember(store, folder)
    return {
        "observe": tip["next"],
        "diagnostic_only": tip["required"],
        "avoid": digest,
        "skip": tip["skip"],
        "forecast_rejected": tip["forecast_rejected"],
        "stop_repetition": True,
        "require_fresh_inputs": True,
        "max_proposals": 0,
        **p.plan.DENY,
    }
