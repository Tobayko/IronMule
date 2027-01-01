"""Recover the earlier measured CPU source files as data, without executing them."""

from __future__ import annotations

import argparse
import difflib
import json
import sys
from pathlib import Path

from ironmule._experience_store import sha

from . import recurrent_archive as archive
from . import recurrent_receipts as receipts
from .recurrent_panel import ROOT, require

PIN = "e6b3f7024f619e73cc54975642d29b0011b642da0a334af5f3c8b914feb9fa06"
DATA = archive.DATA.with_name("epyc-hybrid-sources-20270101.json")
PHASES = ("cal", "unseen", "transfer")


def recover(raw, edits, pin):
    lines = raw.decode().splitlines(keepends=True)
    words = []
    pos = 0
    for start, end, text in edits:
        require(type(start) is type(end) is int and pos <= start <= end <= len(lines)
                and type(text) is str and (end > start or text), "source interval")
        words.extend(lines[pos:start])
        words.append(text)
        pos = end
    answer = ("".join(words) + "".join(lines[pos:])).encode()
    require(sha(answer) == pin, "historical source")
    return answer


def audit():
    bundle = receipts.document(archive.DATA, 1 << 20, archive.PIN)
    delta = receipts.document(DATA, 8192, PIN)
    require(delta["format"] == "hybrid-sources/1" and delta["from"] == "transfer"
            and set(delta["phases"]) == set(PHASES) and not delta["phases"]["transfer"], "source protocol")
    expected = {k: bundle["observations"][k]["start.json"]["source"] for k in PHASES}
    source = {}
    for name, pin in expected["transfer"].items():
        path = ROOT / name
        require(Path(name).suffix == ".py" and path.resolve() == path and path.is_relative_to(ROOT)
                and path.is_file() and path.stat().st_size <= 1 << 20, "source path")
        raw = path.read_bytes()
        require(sha(raw) == pin, "transfer source changed")
        source[name] = raw
    output = {}
    for phase in PHASES:
        changes = delta["phases"][phase]
        target = expected[phase]
        require(changes.keys() <= target.keys() <= source.keys(), "source scope")
        output[phase] = {k: recover(source[k], changes.get(k, []), digest) for k, digest in target.items()}
    return output


def patch(files, phase):
    """Emit a reverse patch for a separate historical checkout only."""
    require(phase in PHASES[:2], "unknown predecessor")
    for name in sorted(files[phase]):
        a, b = (files[k][name].decode().splitlines(keepends=True) for k in ("transfer", phase))
        yield from difflib.unified_diff(a, b, "a/" + name, "b/" + name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--patch", choices=PHASES[:2], help="print a reverse diff, leaving the checkout untouched")
    option = parser.parse_args()
    files = audit()
    if option.patch:
        sys.stdout.writelines(patch(files, option.patch))
    else:
        print(json.dumps({"matched_files": {k: len(v) for k, v in files.items()}, "executed": False, "g2": False}))
