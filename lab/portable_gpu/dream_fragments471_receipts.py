"""Replay all 195 isolated actions. Nothing in an input archive is executed."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments469_host as host
from . import dream_fragments469_listing as listing
from . import dream_pipeline442_receipts as prior
from . import dream_slots461_receipts as old
from .dream_match import need

build = host.build
gen = build.gen
get = prior.get
same = prior.same
index = prior.index
digest = prior.digest
unpack = prior.unpack
LOCK = "7ff516c6bcf2d5a0f2fa451621576019e64241ebaf5954edce40bfe35b572d46"
ASSEMBLY = "a1f25cb64f8a8411682ff40e080c0681ecc20cce1180363770dfc5a75003a92c"


text = old.text


class Processes(prior.prior.Processes):
    def __init__(self, raw):
        self.elapsed = {}
        self.workers = set()
        jobs = get(raw, "jobs471")
        names = {"spent470.json", "built470.json"}
        names.update(f"answer470-{k}.json" for k in gen.CPU)
        for k in gen.ARMS:
            names.update(
                (
                    f"spent-{k}a.json",
                    f"built-{k}a.json",
                    f"window-{k}.json",
                )
            )
        need(set(jobs) == names and not names & raw.keys(), "incomplete job inventory")
        self.raw = raw | {k: encode(v) + b"\n" for k, v in jobs.items()}
        self.monitors = get(raw, "monitors471")
        self.last = 0

    window = prior.old.Provenance.window

    def summary(self, count):
        need(
            len(self.workers) == len(self.elapsed) == count,
            "incomplete runtime receipts",
        )
        return {
            "workers": count,
            "elapsed": sum(self.elapsed.values()),
            "last": self.last,
        }


def frozen(raw):
    need(sha(raw["locked469.json"]) == LOCK, "changed preparation")
    vault = get(raw, "locked469")
    root = Path(__file__).parents[2]
    for name, pin in vault["sources"].items():
        data = (root / name).read_bytes() if "/" in name else raw[name]
        need(sha(data) == pin, "source changed")
    for name, pin in get(raw, "manifest469")["inputs"].items():
        need(sha(raw[name]) == pin, "foreign material")
    need(
        vault["predecessor"] == sha(encode(get(raw, "lesson467"))), "wrong predecessor"
    )
    recipe = gen.recipe(raw)
    same(get(raw, "policy469"), recipe)
    same(vault["order"], list(gen.ARMS))
    steps = build.arguments(raw)
    same(steps, get(raw, "steps469"))
    original = get(raw, "catalog469")
    build.old.verify(original, raw)
    stock = unpack(raw["stock293.z"])
    need(sha(stock) == original[build.HEADER], "unverified stock")
    before, headers = build.headers(stock, raw)
    units = {}
    for arm, source in headers.items():
        key = sha(source)
        units[arm] = {
            "header": key,
            "sources": sha(encode(original | {build.HEADER: key})),
            "recipe": sha(encode(steps)),
        }
    plan = build.contract(raw) | {
        "study": build.PROTOCOL,
        "policy": sha(raw["policy469.json"]),
        "parent": "fragments_of_pipeline449",
        "control": {k: sha(before[gen.ancestor(k)]) for k in gen.ARMS},
        "sources": units,
    }
    same(plan, get(raw, "begin469"))
    need(
        sha(encode(plan)) == vault["plan"] and index(vault["t"]), "changed translation"
    )
    return plan, steps, stock, vault["t"]


def projections(jobs, plan, stock):
    raw = jobs.raw
    cpp, header, rows = host.program(stock, raw)
    headers = {k: p["header"] for k, p in plan["sources"].items()}
    guard = get(raw, "guard469")
    same(
        guard,
        {
            "cpp": sha(cpp),
            "decl": sha(header),
            "headers": headers,
            "rows": rows,
            "mutation": (
                dict.fromkeys(
                    (
                        "caller",
                        "outer",
                        "synchronization",
                        "limit",
                        "name",
                        "marker",
                        "tile",
                    ),
                    20,
                )
                | dict.fromkeys(
                    (
                        "capacity",
                        "channel",
                        "column",
                        "dot",
                        "ordering",
                        "right",
                        "rounding",
                    ),
                    16,
                )
                | dict.fromkeys(("coefficient", "period", "wrong_pair"), 8)
            ),
        },
    )
    assembly = text(raw["assembly470.z"], 1239707)
    args = get(raw, "begin419b")["args"]
    need(
        len(args) == 4
        and "-fsanitize=undefined,bounds" in args[0]
        and "-fno-sanitize-recover=all" in args[0]
        and "-ffp-contract=off" in args[0]
        and unpack(raw["cpp470.z"]) == cpp
        and unpack(raw["header470.z"]) == header
        and sha(assembly) == ASSEMBLY
        and b"__ubsan_handle" in assembly
        and all(b"Trace_" + k.encode() + b"E" in assembly for k in gen.CPU),
        "wrong host build",
    )
    names = list(gen.CPU)
    desc = {
        "args": args,
        "sources": headers,
        "program": sha(cpp),
        "header": sha(header),
        "order": names,
        "oracle": sha(raw["expected414.json"]),
        "supervisor": sha(raw["direct251.py"]),
        "runner": sha(raw["host470.py"]),
        "lowering": sha(Path(host.__file__).read_bytes()),
        "body": host.host.BODY,
        "challenge": sha(raw["guard469.json"]),
        "simulation": True,
    }
    same(get(raw, "begin470"), desc)
    compiled = get(raw, "built470")
    same(desc, {k: compiled[k] for k in desc})
    need(
        set(compiled) == set(desc) | {"binary", "objects", "stages"}
        and digest(compiled["binary"])
        and digest(compiled["objects"]),
        "bad artifacts",
    )
    oracle = get(raw, "expected414")
    need(
        oracle["count"] == 96
        and oracle["from_cpu"] == 72
        and oracle["output_bytes"] == 886784 * 4,
        "unexpected inputs",
    )
    same(
        get(raw, "spent470"),
        {
            "image": compiled["binary"],
            "menu": oracle["vectors"],
            "expanded": prior.EXPANDED,
            "expected": oracle["expect"],
            "order": names,
        },
    )
    elapsed = sum(
        jobs.accept(s, "lanes" + str(i), v)
        for i, (s, v) in enumerate(zip(compiled["stages"], args[:3], strict=True))
    )
    jobs.window(get(raw, "cc470"), elapsed)
    labels = []
    for i, k in enumerate(names):
        record = get(raw, "answer470-" + k)
        same(
            record,
            {
                "arm": k,
                "actual": prior.EXPANDED,
                "length": 816 * 8192,
                "stage": record["stage"],
                "identical": True,
                "start": record["start"],
                "end": record["end"],
            },
        )
        jobs.window(
            record,
            jobs.accept(
                record["stage"], "lanes" + str(i + 3), args[3] + [k], prior.EXPANDED
            ),
        )
        labels.append(sha(encode(record)))
    release = jobs.summary(15) | {
        "control": sha(encode(labels)),
        "expected": prior.EXPANDED,
        "devices": 0,
        "granted": "isolated_compilation_only",
        "oracle": 816 * 2048,
        "activation": False,
        "g2": False,
        "toolchain": plan["toolchain"],
    }
    same(get(raw, "release470"), release)
    return release


def bound_listing(asm, receipt, arm):
    """The encoded words alone cannot authenticate a mnemonic or a constant.

    Bind the original stdout from nvdisasm before accepting any decoded
    operand. The process monitor, expected image, tool and section are
    checked independently by native().
    """
    need(
        type(asm) is bytes and sha(asm) == receipt["step"]["stdout"],
        "substituted disassembly transcript",
    )
    return listing.parse(asm, receipt["image"], arm)


def substitution_checks(raw):
    totals = {"offset": 0, "word_lo": 0, "word_hi": 0, "text": 0}
    for arm in gen.ARMS:
        receipt = get(raw, "asm-" + arm)
        blob = text(raw["sass-" + arm + ".z"], 512 << 10)
        need(bool(bound_listing(blob, receipt, arm)), "missing disassembly")
        # A separate text-only change keeps both hex words intact.
        low = blob.index(b"/* 0x")
        label = blob.index(b"0x28]")
        need(label < low, "missing constant-bank control")
        for field, pos in (
            ("offset", blob.index(b"/*0000*/") + 4),
            ("word_lo", low + 8),
            ("word_hi", len(blob) - 9),
            ("text", label),
        ):
            b = bytearray(blob)
            b[pos] = ord("1") if b[pos] == 48 else ord("0")
            if field != "text":
                try:
                    listing.parse(bytes(b), receipt["image"], arm)
                except ValueError:
                    pass
                else:
                    raise ValueError("unverified encoded site")
            try:
                bound_listing(bytes(b), receipt, arm)
            except ValueError:
                totals[field] += 1
            else:
                raise ValueError("missed transcript substitution")
    return totals


def native(jobs, plan, stages):
    raw = jobs.raw
    submitted = sha(raw["begin469.json"])
    shapes = get(raw, "signatures471")
    script = get(raw, "images294")
    units = {}
    members = []
    for arm in gen.ARMS:
        tag = arm + "a"
        state = get(raw, "built-" + tag)
        same(get(raw, "spent-" + tag), {"arm": arm, "begin": submitted})
        same(
            [state["arm"], state["begin"], state["device_execution"]],
            [arm, submitted, False],
        )
        clock = get(raw, "window-" + arm)
        need(
            clock["stamp"] == sha(raw["built-" + tag + ".json"]),
            "different artifact receipt",
        )
        elapsed = sum(
            jobs.accept(job, tag + str(i), prior._invoke(raw, s))
            for i, (job, s) in enumerate(zip(state["stages"], stages, strict=True))
        )
        jobs.window(clock, elapsed)
        stamp = get(raw, "asm-" + arm)
        image = stamp["image"]
        info = shapes[arm]
        entry = unpack(raw["entry-" + arm + ".z"])
        need(
            sha(entry) == image["entry"]
            and image["image"] == state["cubin"]
            and gen.symbol(arm) == image["section"] == ".text." + info["name"]
            and entry.startswith(b".entry " + info["name"].encode() + b"(")
            and info["extent"] == 60
            and info["parameters"] == 9
            and digest(info["info"])
            and all(info[k] == image[k] for k in ("registers", "image", "code"))
            and image["unchanged"] == 128
            and index(state["bytes"])
            and all(digest(state[k]) for k in ("archive", "ptx", "object", "cubin"))
            and state["bytes"] >= image["bytes"] > 0,
            "wrong kernel identity",
        )
        blocks = 2 if gen.flags(arm)[0] else 1
        check = (
            b"\n.maxntid 256, 1, 1\n.minnctapersm "
            + str(blocks).encode("ascii")
            + b"\n"
        )
        need(
            entry.count(b".maxntid") == entry.count(b".minnctapersm") == 1
            and check in entry
            and b".maxnreg" not in entry
            and b".reqntid" not in entry,
            "wrong launch constraint",
        )
        units[arm] = {
            "object": state["object"],
            "cubin": state["cubin"],
            "code": image["code"],
            "registers": image["registers"],
            "entry": image["entry"],
            "header": plan["sources"][arm]["header"],
            "compiler_ns": elapsed,
        }
    need(
        set(shapes) == set(gen.ARMS)
        and len({u["cubin"] for u in units.values()}) == 20,
        "incomplete named builds",
    )
    for arm in gen.ARMS:
        stamp = get(raw, "asm-" + arm)
        asm = text(raw["sass-" + arm + ".z"], 512 << 10)
        need(
            stamp["tool"] == script["kit"]
            and stamp["argv"] == script["argv"]
            and stamp["blocked"] is True
            and stamp["end"] - stamp["start"] == stamp["elapsed_ns"],
            "disassembly changed",
        )
        proctime = jobs.accept(
            stamp["step"],
            "dis" + arm,
            prior._invoke(raw, ["/kit/nvdisasm", *stamp["argv"]]),
            sha(asm),
        )
        jobs.window(stamp, proctime)
        lines = bound_listing(asm, stamp, arm)
        units[arm]["disassembler_ns"] = proctime
        units[arm]["sites"] = len(lines)
        units[arm]["same_code"] = sorted(
            k for k in gen.ARMS if k != arm and units[k]["code"] == units[arm]["code"]
        )
    private = get(raw, "native471")
    need(
        private["private"] is True
        and private["execute"] is False
        and digest(private["archive"])
        and index(private["size"]),
        "invalid recovery archive",
    )
    for (arm, k), (alias, name, n, pin) in zip(
        [(arm, k) for k in ("object", "ptx", "cubin") for arm in gen.ARMS],
        private["parts"],
        strict=True,
    ):
        expected = get(raw, "built-" + arm + "a")
        same([alias, name, pin], [arm, k, expected[k]])
        need(index(n) and (k != "cubin" or n == expected["bytes"]), "unexpected part")
        members.append(n)
    need(len(members) == 60, "incomplete object archive")
    return units


def replay(raw):
    plan, steps, base, stamp = frozen(raw)
    ledger = Processes(raw)
    ledger.last = stamp
    projections_checked = projections(ledger, plan, base)
    images = native(ledger, plan, steps)
    need(set(ledger.elapsed) == set(ledger.monitors), "unclaimed monitors")
    return {
        "builds": images,
        "negative_listings": substitution_checks(raw),
        "code_count": len({k["code"] for k in images.values()}),
        "host": projections_checked,
        "ledger": ledger.summary(195),
        "unchanged": 128,
        "g2": False,
        "service_result": None,
        "device_execution": False,
    }
