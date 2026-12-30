"""Fresh, two-panel admission for the private live-Y 35B service experiment.

No state from the isolated study can authorize a champion. The supervisor
supplies independent anchors. An on-device recheck precedes any HTTP trial.
"""

from __future__ import annotations

import functools
import json
import os
from pathlib import Path

from ironmule._experience_store import DIGEST, encode, sha

from . import generation_bundle
from . import profile_live_binding as binding
from . import profile_live_bridge as bridge
from . import profile_live_pair as pair
from . import profile_live_panel as panel
from . import profile_live_recheck as recheck

VERSION = "j8-j16-live-y-v1"
LIVE = "IRONMULE_PROFILE_LIVE"
KEYS = (LIVE, LIVE + "_STUDY", LIVE + "_TIP")
CLOSED = frozenset(
    (
        "2e1796fc328ecb575f203ffc969e5a9e965eea326b725df42d12217e571ef506",
        "7f0db1f6ee4aa474e5a66ffe6a593fb0c58a3484516b215c8d9e6f0813b1b0b9",
    )
)
MODULES = (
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


def require(ok, label):
    if not ok:
        raise ValueError(f"unverified live MMQ service ({label})")


def editor():
    """Import the six co-located build modules only for this protocol."""
    from . import profile_live_native

    return binding.checked(profile_live_native)


def sources():
    native = editor()
    paths = [Path(__file__).with_name(k + ".py") for k in MODULES]
    require(
        all(p.is_file() and not p.is_symlink() for p in paths)
        and Path(native.__file__) in paths,
        "changed live sources",
    )
    return paths


def anchors():
    ticket, study, tip = (os.environ.get(name) for name in KEYS)
    require(
        all(type(s) is str and DIGEST.fullmatch(s) for s in (ticket, study, tip))
        and len({ticket, study, tip}) == 3
        and "0" * 64 not in (ticket, study, tip),
        "missing or repeated supervisor anchor",
    )
    return {"version": recheck.VERSION, "ticket": ticket, "study": study, "tip": tip}


def receipts(info, card, j8, j16):
    """Derive the exact runtime fields after independent local panel validation."""
    from . import profile_trial as t

    require(
        type(info) is dict
        and set(info) == {"version", "ticket", "study", "tip"}
        and info["version"] == recheck.VERSION,
        "ticket schema",
    )
    ids = [info[k] for k in ("ticket", "study", "tip")] + [
        card["device_sha256"],
        j8,
        j16,
    ]
    require(
        all(type(v) is str and DIGEST.fullmatch(v) for v in ids)
        and len(set(ids)) == len(ids)
        and not set(ids).intersection(CLOSED)
        and not set(ids).intersection(
            ("0" * 64, binding.HEADER, binding.PIN, panel.BUILD, pair.BUILD)
        )
        and not set(ids).intersection(
            t.HISTORICAL
            + t.PREVIOUS_DUAL
            + t.PREVIOUS_SHORT
            + t.PREVIOUS_WAKE
            + t.PREVIOUS_BEFORE
        ),
        "stale or repeated receipt",
    )
    entry = {
        "version": VERSION,
        "header": binding.HEADER,
        "build": panel.BUILD,
        "device": card["device_sha256"],
        "panel": j8,
    }
    t.validate(entry, card, short=True, before=True, prefix=True, live=True)
    require(card.get("arch") == "x86_64", "host")
    return {
        "profile_mmq": entry,
        "profile_pair": {"build": pair.BUILD, "panel": j16},
        "profile_live": info.copy(),
    }


def _inputs(root):
    bundle, worker = root / "screening", root / "pair"
    return (
        sha(bridge.package(bundle, worker)),
        sha(generation_bundle._read(bundle / "panel.zip", 32 << 20)),
        sha(generation_bundle._read(worker / "panel.zip", 32 << 20)),
    )


@functools.lru_cache(maxsize=1)
def _grade(root, raw, expected, pins):
    # Repeated generation identity checks may reuse an audit only after the
    # caller re-reads both manifests, executable packages, ticket and captures.
    target = json.loads(expected)
    info = target["anchors"]
    result = recheck.recheck(
        raw,
        digest=info["ticket"],
        study=info["study"],
        tip=info["tip"],
        hardware=target["hardware"],
        bundle=root / "screening",
        worker=root / "pair",
        panel_zip=root / "screening" / "panel.zip",
        pair_zip=root / "pair" / "panel.zip",
    )
    require(_inputs(root) == pins, "isolation artifacts changed during recheck")
    return encode(result)


def audit(root, card, j8, j16):
    """Read the real ticket. A changed input invalidates the process-local cache."""
    from . import cuda_dream

    info = anchors()
    root = Path(root).absolute()
    require(
        root.resolve() == root and encode(cuda_dream._hardware()) == encode(card),
        "changed host",
    )
    receipts_for_trial = receipts(info, card, j8, j16)
    sources()
    raw = generation_bundle._read(root / "live-ticket.json", 2048)
    ticket, _ = recheck._read(raw, info["ticket"], info["study"], info["tip"], card)
    pins = _inputs(root)
    require(
        pins == (ticket["package"], j8, j16)
        and (ticket["j8_receipt"], ticket["j16_receipt"]) == (j8, j16),
        "panel binding",
    )
    expected = encode({"anchors": info, "hardware": card})
    result = _grade(root, raw, expected, pins)
    require(
        result
        == encode(
            dict(
                **info,
                hardware=card,
                header=binding.HEADER,
                j8=j8,
                j16=j16,
                comparisons=[198, 18],
                g2=False,
                serving_authorized=False,
            )
        ),
        "incomplete isolation",
    )
    return receipts_for_trial


def frozen_screen(directory):
    """Inspect an actual frozen screen independently of all JSON receipts."""
    from . import cuda_dream, generation_build

    path = Path(directory).absolute()
    require(path.resolve() == path and path.parent.name == "builds", "screen path")
    images = cuda_dream._binary(path)
    require(path.name == sha(encode(images)), "wrong frozen image directory")
    generation_build._verified(path, images, mixed_plan="screen")
    generation_build.strategy_exports(path, "screen", None)
    editor().verify_exports(path, True)
    require(cuda_dream._binary(path) == images, "changed frozen screen")
    return images


def screen_pin(images, ticket, previous):
    """The supervisor binds its separate build observation to one transition."""
    from ironmule import layout_policy

    layout_policy.native(images)
    require(
        all(
            type(x) is str and DIGEST.fullmatch(x) and x != "0" * 64
            for x in (ticket, previous)
        )
        and ticket != previous,
        "screen anchors",
    )
    return sha(encode({"images": images, "ticket": ticket, "previous": previous}))


def preflight(archive):
    """Require the full pair of untimed correctness checks on an assigned G2 trial."""
    scope = archive["scope"]
    live = "profile_live" in scope["runtime"]
    assigned = live and "strategy" in scope
    require(("live_preflight" in archive) == assigned, "wrong specialist preflight")
    if assigned:
        from . import profile_live_probe as probe

        champion, screen = archive["champion"], archive["screen"]
        require(
            champion is not None
            and champion["runtime"].get("profile_live")
            == scope["runtime"]["profile_live"],
            "foreign incumbent",
        )
        probe.verify(
            screen["live_preflight"],
            champion,
            screen,
            screen["live_preflight"]["binary"],
        )
        probe.verify(
            archive["live_preflight"],
            champion,
            screen,
            scope["binary"],
            plan=scope["strategy"],
        )
