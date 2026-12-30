"""Reproduce the live-Y service overlay independently of the two device panels.

The worker knows no provider credentials. Keep this archive separate from the
earlier panel inventory. The trusted receiver retains its own archive digest.
"""

from __future__ import annotations

import os
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import profile_live_binding as binding
from . import profile_worker as worker

# Deliberately independent of the runtime's enumeration.
GENERATION = (
    "profile_live_service",
    "profile_live_probe",
    "profile_live_recheck",
    "profile_live_binding",
    "profile_live_native",
    "profile_y_native",
    "profile_live_y",
    "profile_live_routes",
    "profile_live_build",
    "profile_live_review",
    "profile_live_panel",
    "profile_live_pair",
    "profile_live_chain",
    "profile_live_bridge",
    "profile_y_binding",
    "profile_y_bridge",
    "profile_y_panel",
    "profile_y_copy",
    "profile_y_session",
    "profile_live_pair_build",
    "profile_feedback",
    "profile_routes",
)
INVENTORY = "live-service.sha256"
STATIC = frozenset(("setup.sh", "stage.sh", "seed.json", "routes.json"))
_ANCHORS = b"""test -s /work/live-ticket.json
for key in IRONMULE_PROFILE_LIVE IRONMULE_PROFILE_LIVE_STUDY IRONMULE_PROFILE_LIVE_TIP; do
    [[ ${!key} =~ ^[0-9a-f]{64}$ ]] || exit 3
done
[[ "$(sha256sum /work/live-ticket.json | cut -d' ' -f1)" == "$IRONMULE_PROFILE_LIVE" ]] || exit 3
"""
require = worker._need


def _script(name, raw):
    source = worker._script(raw, setup=name == "setup.sh")
    anchor = b"umask 077\n"
    require(
        source.count(anchor) == 1 and source.count(b"inventory.txt") == 1,
        "launch template",
    )
    # Require the caller's three externally supplied values even before downloading.
    return source.replace(anchor, anchor + _ANCHORS).replace(
        b"inventory.txt", INVENTORY.encode()
    )


def assemble(base):
    """The frozen prior supplies only the script templates, model seed and CPU planner."""
    previous = worker._previous(base)
    current = worker._inputs(previous, None)
    files = {
        name: data
        for name, data in current.items()
        if name.startswith("im/") or name in STATIC
    }
    generated = binding.sources()
    for module in GENERATION:
        name = module + ".py"
        files[worker.LAB + name] = (
            generated[name]
            if name in generated
            else worker._read(Path(__file__).with_name(name))
        )
    for name in ("setup.sh", "stage.sh"):
        files[name] = _script(name, files[name])
    files[INVENTORY] = worker._manifest(files)
    return files


def check(files, expected):
    """Only compare with a digest fixed by the caller before transfer."""
    require(
        type(expected) is str and DIGEST.fullmatch(expected) and type(files) is dict,
        "release pin",
    )
    require(
        all(
            type(n) is str
            and n.isascii()
            and all(c.isalnum() or c in "_./-" for c in n)
            and not Path(n).is_absolute()
            and ".." not in Path(n).parts
            and Path(n).as_posix() == n
            and type(value) is bytes
            and 0 < len(value) < worker.LIMIT
            for n, value in files.items()
        )
        and {n for n in files if not n.startswith("im/")} == {*STATIC, INVENTORY},
        "service members",
    )
    require(
        files[INVENTORY]
        == worker._manifest({n: v for n, v in files.items() if n != INVENTORY})
        and sha(worker._pack(files)) == expected,
        "live release changed",
    )
    for name, body in binding.sources().items():
        require(files.get(worker.LAB + name) == body, "live overlay mismatch")
    for module in GENERATION:
        require(worker.LAB + module + ".py" in files, "missing live code")
    return sha(files[INVENTORY])


def stage(base, root, expected):
    """Stage only freshly regenerated trusted bytes in an empty local directory."""
    files = assemble(base)
    check(files, expected)
    root = Path(root).absolute()
    require(root == root.resolve(), "redirected staging root")
    root.mkdir(mode=0o700)
    for name, raw in files.items():
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True, mode=0o700)
        with dest.open("xb") as stream:
            os.fchmod(stream.fileno(), worker._mode(name))
            stream.write(raw)
    worker._verify_files(root, files)
    return files


def describe(base):
    from . import profile_contract

    files = assemble(base)
    digest = sha(worker._pack(files))
    return {
        "release": digest,
        "members": len(files),
        "inventory": check(files, digest),
        "sources": profile_contract.fingerprints(files, live_release=digest),
        "overlay": sha(encode({k: sha(v) for k, v in binding.sources().items()})),
        "serving_authorized": False,
        "g2": False,
    }
