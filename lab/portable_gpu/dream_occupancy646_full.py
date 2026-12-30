"""One controller-selected live-column bound, verified across all compiler stages.

The operation extends an existing synthesized tensor path. A new arbitrary
implementation would require independent evidence for every instruction.
This verifier cannot certify such an implementation.
"""

from ironmule import expert_tile_capacity as capacity
from ironmule._experience_store import encode, sha

from . import dream_occupancy642_predict as planner
from .dream_match import need

parent = planner.baseline
im = parent.im
POLICY = "b3d4a0d3296aef928008b91aa418fdc51cf933870eadd4b29cf561771048b597"
CUBIN = "3cbf5dd3afbd351883228090a39c75a699a3d5ad2111acdf204d317c6ba03334"
PTX = "6f71e34897024a39bc6a1fd85878a1c6d50d8e95afda91a2865b74720699d67a"
RECEIPT = "44e3c5a08d649997df9200a8ce80400f72b00d7cfb56e50b58e2623cead0c6e2"
CUDA_LINE = b"if (word!=0u && static_cast<unsigned>(live)-1u<2u) {"
PTX_LINE = b"\tsetp.lt.u32 \t%p82, %r1105, 2;"
SITE = 1038
GE = bytes.fromhex("0c780002020000007060f20300e40f00")
SECTION = parent.section("im_columns631_7")


def select(policy, table, calibration):
    need(
        sha(encode(policy)) == POLICY
        and policy["decision"] == planner.decide(table, calibration),
        "different forecast",
    )
    choice = capacity.Bound(planner.stage().capacity, policy["decision"]["bound"])
    need(
        choice == capacity.Bound(4, 4)
        and policy["decision"]["actions"]["4"]["changed"] == [3, 4],
        "changed ablation",
    )
    return choice


def literal(before, after, start, original, replacement):
    """Check all bytes, including any padding, before and after the literal."""
    need(
        type(before) is bytes
        and type(after) is bytes
        and len(before) == len(after)
        and type(start) is int
        and 0 <= start < len(before)
        and type(original) is int
        and type(replacement) is int
        and 0 <= original < replacement <= 255
        and before[start] == original
        and after[start] == replacement,
        "wrong literal",
    )
    a, b = memoryview(before), memoryview(after)
    need(
        a[:start] == b[:start] and a[start + 1 :] == b[start + 1 :],
        "unregistered byte change",
    )
    return start


def header(choice, source):
    need(
        type(choice) is capacity.Bound
        and choice == capacity.Bound(4, 4)
        and type(source) is bytes
        and sha(source) == parent.HEADER
        and source.count(CUDA_LINE) == 1,
        "unexpected parent source",
    )
    at = source.index(CUDA_LINE) + CUDA_LINE.index(b"2u")
    target = source.replace(
        CUDA_LINE, CUDA_LINE.replace(b"2u", f"{choice.retained}u".encode())
    )
    literal(source, target, at, 50, 48 + choice.retained)
    need(
        target.count(b"<<<block_nums_xy_tiling, block_dims, 18720, stream>>>") == 1,
        "changed launch",
    )
    return target


def check_text(before, after, choice):
    need(
        type(choice) is capacity.Bound
        and choice == capacity.Bound(4, 4)
        and type(before) is type(after) is bytes
        and sha(before) == parent.BODY
        and len(before) == 44160
        and before.count(GE) == 1
        and before.index(GE) == 16 * SITE,
        "unknown comparison",
    )
    return literal(before, after, SITE * 16 + 4, 2, choice.retained)


def verify(cube, ptx, control, program, receipt, choice):
    """The actual new device image and PTX are inputs. Never manufacture either."""
    need(
        type(control) is type(cube) is type(ptx) is type(program) is bytes
        and sha(control) == CUBIN
        and sha(program) == PTX
        and program.count(PTX_LINE) == 1
        and sha(encode(receipt)) == RECEIPT
        and receipt["image"] == CUBIN
        and receipt["section"] == SECTION
        and receipt["code"] == parent.BODY
        and receipt["specializations"] == 128
        and type(choice) is capacity.Bound
        and choice == capacity.Bound(4, 4),
        "unbound family",
    )
    p = program.index(PTX_LINE) + PTX_LINE.index(b"2;")
    literal(program, ptx, p, 50, 48 + choice.retained)
    old, body, family, attrs = parent.frozen._unit(control, SECTION)
    new, actual, fall, other = parent.frozen._unit(cube, SECTION)
    offset = check_text(body, actual, choice)
    need(
        (family, attrs) == (fall, other)
        and family == receipt["other_sections"]
        and new == old | {"code": sha(actual)}
        and old["registers"] == 118
        and control.count(body) == cube.count(actual) == 1
        and control.index(body) == cube.index(actual),
        "changed siblings or resource use",
    )
    absolute = literal(control, cube, control.index(body) + offset, 2, choice.retained)
    sig = im.device.signature(cube, SECTION[6:], [8] * 6 + [4] * 3)
    need(
        all(receipt[k] == v for k, v in sig.items() if k not in ("image", "code"))
        and sig["image"] == sha(cube)
        and sig["code"] == sha(actual)
        and sig["extent"] == 60
        and sig["parameters"] == 9,
        "changed ABI",
    )
    decl = im.entry(ptx, SECTION)
    earlier = im.entry(program, SECTION)
    need(
        sha(earlier) == receipt["entry"] and earlier.count(PTX_LINE) == 1,
        "wrong declaration",
    )
    literal(
        earlier,
        decl,
        earlier.index(PTX_LINE) + PTX_LINE.index(b"2;"),
        50,
        48 + choice.retained,
    )
    return (
        dict(
            **(sig | new),
            section=SECTION,
            specializations=128,
            other_sections=family,
            unit=parent.WINNER,
            stack=0,
            frame=0,
            entry=sha(decl),
            patch={
                "ptx": p,
                "elf": absolute,
                "body": offset,
                "site": SITE,
                "old": 2,
                "new": choice.retained,
            },
            parent=RECEIPT,
            service=False,
            eligible=False,
            executed=False,
            grant=False,
        ),
        actual,
        decl,
    )
