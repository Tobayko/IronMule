"""Local inspection, exchange and recovery commands for experience data."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .experience import Memory, directory
from .hw import STORE


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--directory", type=Path, default=directory(STORE))
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("verify", help="check the local journal")
    commands.add_parser("entries", help="list observations")
    for action in ("export", "import", "backup", "restore"):
        command = commands.add_parser(action)
        command.add_argument("archive", type=Path)
    args = parser.parse_args(argv)
    memory = Memory(args.directory)
    try:
        if args.action == "verify":
            result = memory.verify()
        elif args.action == "entries":
            result = list(memory.entries())
        elif args.action == "export":
            result = {"archive": str(memory.export(args.archive))}
        elif args.action == "import":
            result = {"imported": memory.import_file(args.archive)}
        elif args.action == "backup":
            result = {"archive": str(memory.backup(args.archive))}
        else:
            memory.restore(args.archive)
            result = memory.verify()
    except (OSError, ValueError) as exc:
        parser.exit(1, f"{exc}\n")
    print(json.dumps(result, sort_keys=True))
    return 0
