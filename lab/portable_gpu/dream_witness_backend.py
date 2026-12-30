"""Reconcile the two diagnostic objects with the full graph-free backend."""

import itertools
import re

from ironmule._experience_store import sha

from . import cuda_check
from . import dream_backend129 as base
from . import dream_backend132_memory as archive
from . import dream_image129 as fatbin
from . import dream_witness250 as emission
from . import dream_witness253_memory as previous
from .dream_match import need

REPLACE = {0: "mmq", 144: "topk-moe"}
EXPORTS = ("ironmule250_begin", "ironmule250_end", *base.EXPORTS[2:])
INPUTS = (
    base.INPUTS
    | {k: archive.PINS[k] for k in ("link129.json", "pack129.json")}
    | {k: previous.PINS[k] for k in ("cuda250.json", "commands250.json")}
)


def plan(raw):
    """No externally supplied flags or names. Inherit the complete build context."""
    need({k: sha(v) for k, v in raw.items()} == INPUTS, "unverified backend inputs")
    _, staged, recipe = base.check_inputs({k: raw[k] for k in base.INPUTS})
    template, defines, units = base.source.PARSE(recipe)
    prior = base.source.PARSE(raw["cuda250.json"])
    need(
        staged["toolchain"] == prior["toolchain"]
        and template == base.source.PARSE(raw["commands250.json"])
        and len(defines) == 72
        and len(template) == 8
        and not prior["graph_enabled"],
        "incompatible toolchain",
    )
    programs = {}
    for i, name in REPLACE.items():
        need(units[i] == name + ".cu", "wrong observer unit")
        steps = []
        for j, command in enumerate(template):
            argv = [token.replace("mmq", name) for token in command]
            if j in (0, 2):
                argv[1:1] = defines
            if j == 5:
                need(sum("kind=ptx" in a for a in argv) == 1, "unknown fatbinary")
                argv = [a for a in argv if "kind=ptx" not in a]
            steps.append(argv)
        programs[name] = steps
    return programs


def generate(tree, raw):
    plan(raw)
    files = base.generate(tree, {k: raw[k] for k in base.INPUTS})
    revised = emission.sources(tree)
    prior = base.source.PARSE(raw["cuda250.json"])
    need(
        {k: sha(v) for k, v in revised.items()} == prior["inputs"],
        "different instrumentation",
    )
    for name, value in revised.items():
        files["src/ggml-cuda/" + name + ".cu"] = value
    # Compiler and recipe are verified by the parent and are not source headers.
    del files["plan"], files["compile129.py"]
    return files


def objects(raw, compiled):
    """Check cubins embedded in the two host objects, not adjacent files."""
    plan(raw)
    prior = base.source.PARSE(raw["cuda250.json"])
    original = base.source.PARSE(raw["pack129.json"])["objects"]
    link = base.source.PARSE(raw["link129.json"])
    need(
        len(original) == len(set(original)) == 150
        and link["objects"] == original
        and set(compiled) == set(REPLACE.values()),
        "missing or repeated object",
    )
    hashes = original.copy()
    for i, name in REPLACE.items():
        obj = compiled[name]
        _, sections = fatbin.sections(obj)
        device = fatbin.payload(sections[fatbin.FAT][-1], False)
        cuda_check._check_cubin(device, 86)
        need(
            sha(device) == prior["artifacts"][name + "/" + name + ".sm_86.cubin"],
            "changed device contents",
        )
        hashes[i] = sha(obj)
    need(
        len(set(hashes)) == 150
        and {i for i in range(150) if hashes[i] != original[i]} == set(REPLACE),
        "wrong object substitution",
    )
    return hashes


def command(raw):
    plan(raw)
    args = base.source.PARSE(raw["link129.json"])["link"]
    need(
        [v for v in args if v.startswith("/obj/")]
        == [f"/obj/{i}.o" for i in range(150)],
        "link order",
    )
    for i, name in REPLACE.items():
        args[args.index(f"/obj/{i}.o")] = "/new/" + name + ".o"
    return args


def linked_payload(image):
    """Locate exactly one allocated, non-writable fatbin section in an x86-64 DSO."""
    import struct

    need(
        type(image) is bytes
        and 64 <= len(image) <= 128 << 20
        and image[:7] == b"\x7fELF\x02\x01\x01",
        "invalid backend",
    )
    head = struct.unpack_from("<16sHHIQQQIHHHHHH", image)
    offset = head[6]
    size, n, names = head[-3:]
    need(
        head[1:4] == (3, 62, 1)
        and 64 <= offset
        and 0 < names < n
        and size == fatbin.SECTION.size
        and offset + n * size == len(image),
        "backend section table",
    )
    table = list(fatbin.SECTION.iter_unpack(image[offset:]))
    start, extent = table[names][4:6]
    need(
        table[names][1] == 3 and 0 < extent <= 1 << 20 and start + extent <= offset,
        "invalid section names",
    )
    strings = image[start : start + extent]
    candidates = []
    for s in table:
        need(
            0 <= s[0] < len(strings) and b"\0" in strings[s[0] :],
            "invalid section name",
        )
        if strings[s[0] :].split(b"\0", 1)[0] == b".nv_fatbin":
            candidates.append(s)
    need(len(candidates) == 1, "missing GPU image")
    s = candidates[0]
    need(
        s[1:3] == (1, 2) and s[5] > 0 and s[4] + s[5] <= offset, "untrusted GPU section"
    )
    return image[s[4] : s[4] + s[5]]


def inspect_payload(image, objects, hashes):
    """Ensure the complete ordered GPU section is recoverable from the frozen units."""
    import hashlib

    need(
        len(objects) == len(hashes) == len(set(hashes)) == 150,
        "incomplete object manifest",
    )
    payload = linked_payload(image)
    offset = 0
    digest = hashlib.sha256()
    bindings = {}
    for i, (path, pin) in enumerate(zip(objects, hashes, strict=True)):
        obj = base.source.pinned(path, pin, 24 << 20)
        _, sections = fatbin.sections(obj)
        record = sections[fatbin.FAT][-1]
        end = offset + len(record)
        need(end <= len(payload) and record == payload[offset:end], "fatbin mismatch")
        if i in REPLACE:
            bindings[REPLACE[i]] = {
                "position": i,
                "offset": offset,
                "length": len(record),
                "cubin": sha(fatbin.payload(record, False)),
            }
        digest.update(record)
        offset = end
    need(
        offset == len(payload) and sha(payload) == digest.hexdigest(),
        "extra or missing device bytes",
    )
    return {
        "count": len(objects),
        "bytes": offset,
        "sha256": sha(payload),
        "selected": bindings,
    }


def symbols(nm):
    """Distinguish the V250 entry points from all earlier, incompatible packet layouts."""
    need(
        type(nm) is str and 0 < len(nm) <= 8 << 20 and "\0" not in nm,
        "invalid symbol list",
    )
    need(
        not any(
            k in nm
            for k in (
                *base.FORBIDDEN,
                "im125_snapshot",
                "ironmule125_",
                "ironmule181_",
                "ironmule206_",
            )
        ),
        "graph or stale observer",
    )
    rows = re.findall(r"^([a-f0-9]+) ([TtW]) (.+)$", nm, re.MULTILINE)
    public = [
        (a, name)
        for a, kind, name in rows
        if kind == "T"
        and (name.startswith("ironmule") or name == "ggml_backend_cuda_reg")
    ]
    need(
        sorted(n for _, n in public) == sorted(EXPORTS)
        and len({int(a, 16) for a, _ in public if int(a, 16)}) == len(EXPORTS),
        "diagnostic exports",
    )
    slots = []
    for address, kind, name in rows:
        if "im181_snapshot" not in name:
            continue
        match = re.fullmatch(
            r"void im181_snapshot<([0-9]+)>\(im181_ticket, int const\*, ggml_cuda_mm_id_tile_spec const\*, int const\*, int const\*, unsigned int\*\)",
            name,
        )
        need(kind == "W" and match, "unexpected snapshot")
        slots.append((int(match[1]), int(address, 16)))
    need(
        sorted(s for s, _ in slots) == list(range(78))
        and len({a for _, a in slots if a}) == 78,
        "incomplete snapshot routes",
    )
    routes = [
        ("t", "im206_producer(CUstream_st*, ggml_tensor const*, int, int, int, bool)"),
        ("T", "ggml_cuda_mul_mat_q("),
        ("T", "ggml_cuda_launch_mm_ids_helper("),
        ("T", "quantize_scatter_mmq_q8_1_cuda("),
        ("T", "quantize_mmq_q8_1_cuda("),
        ("W", "void topk_moe_cuda<256, false>("),
        ("W", "void topk_moe_cuda<256, true>("),
    ]
    for dtype in (12, 13):
        routes.append(("W", f"void mul_mat_q_case<(ggml_type){dtype}, (ggml_prec)30>("))
        for fused in ("false", "true"):
            routes.append(
                (
                    "t",
                    f"void mul_mat_q<(ggml_type){dtype}, 8, false, (ggml_prec)30, {fused}, false>(",
                )
            )
    for binding, prefix in routes:
        need(
            sum(
                kind == binding
                and name.startswith(prefix)
                and name.endswith(")")
                and bool(int(a, 16))
                for a, kind, name in rows
            )
            == 1,
            "missing specialization",
        )
    return {
        "exports": list(EXPORTS),
        "slots": 78,
        "routes": [prefix for _, prefix in routes],
    }


def protection(image, dynamic, program):
    """Check NX, W^X, RELRO and eager binding. Require the device bytes in one RO LOAD."""
    import struct

    dependencies = base.dependencies(dynamic)
    need(
        re.findall(r"\(FLAGS\)\s+([^\n]+)", dynamic) == ["BIND_NOW"]
        and re.findall(r"\(FLAGS_1\)\s+([^\n]+)", dynamic) == ["Flags: NOW"]
        and not any(
            s in dynamic for s in ("(AUDIT)", "(DEPAUDIT)", "(FILTER)", "(AUXILIARY)")
        ),
        "unsafe dynamic options",
    )
    payload = linked_payload(image)
    start = image.index(payload)
    head = struct.unpack_from("<16sHHIQQQIHHHHHH", image)
    record = struct.Struct("<IIQQQQQQ")
    need(
        head[4] == 0 and head[5] == 64 and head[9:11] == (record.size, 8),
        "unexpected program table",
    )
    headers = list(record.iter_unpack(image[64 : 64 + 8 * record.size]))
    expected = [
        (1, 4),
        (1, 5),
        (1, 4),
        (1, 6),
        (2, 6),
        (7, 4),
        (0x6474E551, 6),
        (0x6474E552, 4),
    ]
    need([row[:2] for row in headers] == expected, "untrusted segment permissions")
    for _, _, offset, virt, phys, size, mem, align in headers:
        need(
            0 <= size <= mem
            and offset + size <= len(image)
            and offset == virt == phys
            and align > 0
            and align & (align - 1) == 0,
            "invalid segment",
        )
    for left, right in itertools.pairwise(headers[:4]):
        need(
            left[7] == right[7] == 4096
            and (left[3] + left[6] + 4095) // 4096 <= right[3] // 4096,
            "overlapping mappings",
        )
    ro, rw, dyn, _, stack, relro = headers[2:]
    need(
        ro[2] <= start
        and start + len(payload) <= ro[2] + ro[5]
        and not stack[5]
        and not stack[6]
        and rw[2] == relro[2] <= dyn[2]
        and dyn[2] + dyn[5] <= relro[2] + relro[5] <= rw[2] + rw[5]
        and (relro[2] + relro[5]) % 4096 == 0,
        "unprotected payload or dynamic table",
    )
    # Require the tool's segment view to agree with the independent binary parse.
    names = ("LOAD", "LOAD", "LOAD", "LOAD", "DYNAMIC", "TLS", "GNU_STACK", "GNU_RELRO")
    rows = [
        line.split()
        for line in program.splitlines()
        if line.split() and line.split()[0] in names
    ]
    need(len(rows) == len(headers), "program header report")
    for name, row, header in zip(names, rows, headers, strict=True):
        need(
            row[0] == name
            and tuple(int(v, 16) for v in row[1:6]) == header[2:7]
            and "".join(row[6:-1]) == {4: "R", 5: "RE", 6: "RW"}[header[1]]
            and int(row[-1], 16) == header[7],
            "segment report mismatch",
        )
    return {
        "dependencies": dependencies,
        "nx": True,
        "relro": True,
        "bind_now": True,
        "readonly_device_bytes": len(payload),
    }
