"""Read-only local dashboard for a contiguous CUDA Dream study. Never activates a worker."""

from __future__ import annotations

import argparse
import json
import re
import tempfile
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from threading import Lock

from . import generation_bundle as bundle
from . import verify_generations

PAGE = Path(__file__).with_name("dashboard.html")


def _generation(n):
    return f"G{n}" if n else "Original"


def _loads(rounds):
    def change(row, width, key):
        if width == "quality":
            scores = row["quality"]
            return 100 * (scores["B"][key] / min(scores[a][key] for a in ("A", "AA")) - 1)
        return -100 * row["performance"][width][key]["relative_gain"]

    return [
        {
            "label": "Gemischt" if w == "quality" else f"{w} Anfragen",
            "median": [change(row, w, "ttft_p50_ms") for row in rounds],
            "tail": [change(row, w, "ttft_p95_ms") for row in rounds],
        }
        for w in ("2", "4", "8", "16", "quality")
    ]


def _trial(index, parent, result, folder):
    report = result["diagnosis"]
    rows = []
    for order in report["orders"]:

        def pair(key, row=order):
            return [row[key]["stronger_control"], row[key]["candidate"]]

        rows.append(
            {
                "order": order["order"].replace(",", "/"),
                "throughput": pair("output_tps"),
                "ttft": pair("ttft_p50_ms"),
                "p95": pair("ttft_p95_ms"),
            }
        )
    passed = result["status"] == "passed"
    detail = f"Beide Reihenfolgen bestanden. {_generation(result['generation'])} qualifiziert."
    if not passed:
        labels = (
            ("answer", "Antwortvergleich"),
            ("output_tps", "Durchsatz"),
            ("ttft", "Zeit zum ersten Token"),
            ("latency", "Latenz"),
            ("quality", "Qualitätsprüfung"),
        )
        why = [
            tag
            for key, tag in labels
            if any(key in reason.lower() for reason in report["reasons"])
        ]
        detail = (
            "Veto wegen "
            + ", ".join(why or ["Messgrenzen"])
            + f". {_generation(parent)} bleibt erhalten."
        )
    archive = bundle._json(folder / "archive.json")
    upper = [
        arm["after"].get("gate", {}).get("interval", [None, None])[1]
        for period in archive["rounds"]
        for arm in period["arms"]
    ]
    return {
        "id": f"Versuch {index}",
        "parent": _generation(parent),
        "status": "pass" if passed else "veto",
        "matched": result["answers"],
        "total": result["answers"],
        "ppl": max(upper) if None not in upper else None,
        "rows": rows,
        "loads": _loads(bundle._json(folder / "verdict.json")["rounds"]),
        "detail": detail,
    }


def _inventory(root):
    if root.is_symlink() or not root.is_dir():
        raise ValueError("unavailable study")
    folders, pending = [], []
    for folder in root.iterdir():
        if folder.name.isdigit() or folder.name.startswith("pending-"):
            if (
                not bundle._TRIAL.fullmatch(folder.name.removeprefix("pending-"))
                or folder.is_symlink()
                or not folder.is_dir()
            ):
                raise ValueError("unsafe trial directory")
            (pending if folder.name.startswith("pending-") else folders).append(folder)
    folders.sort(key=lambda f: int(f.name))
    if len(pending) > 1 or (
        pending and folders and int(pending[0].name[8:]) <= int(folders[-1].name)
    ):
        raise ValueError("ambiguous pending trial")
    return folders, pending


def _signature(folders):
    # The display cache never participates in qualification.
    items = []
    for folder in folders:
        for path in sorted(folder.iterdir()):
            if path.name in bundle._ALLOWED:
                st = path.lstat()
                items.append((path, st.st_ino, st.st_ctime_ns, st.st_size))
    return items


def _review(folders):
    # Never open the live database, pending data, keys, or logs. Pin immutable
    # copies under the same byte and file restrictions as portable replay.
    with tempfile.TemporaryDirectory() as work:
        study = Path(work)
        left = bundle._MAX_TOTAL
        for folder in folders:
            staged = study / folder.name
            staged.mkdir()
            names = bundle._files(
                bundle._json(folder / "scope.json"),
                bundle._json(folder / "verdict.json")["passed"],
            )
            if folder == folders[-1]:
                names.add("experience.zip")
            for name in sorted(names):
                data = bundle._read(
                    folder / name, min(left, bundle._limit(f"{folder.name}/{name}"))
                )
                left -= len(data)
                (staged / name).write_bytes(data)
        # after.json describes the historical decision. No claim about a
        # subsequent rollback or the identity of the worker currently serving.
        latest = study / folders[-1].name
        (study / "status.json").write_bytes(bundle._read(latest / "after.json", left))
        report = verify_generations.verify(study, explain=True)
        scope = bundle._json(latest / "scope.json")
        trials, parent = [], 0
        for index, (folder, trial) in enumerate(
            zip(folders, report["trials"], strict=True), 1
        ):
            trials.append(_trial(index, parent, trial, study / folder.name))
            parent = trial["generation"]
        return {
            "trials": trials,
            "champion": _generation(parent),
            "device": scope["hardware"].get("gpu"),
            "model": scope.get("model"),
        }


class Observer:
    def __init__(self, root):
        self.root = root
        self.signature = self.review = None

    def snapshot(self):
        now = datetime.now(timezone.utc).isoformat()
        data = {
            "updated": now,
            "observed": None,
            "running": None,
            "budget": None,
            "champion": None,
            "trials": [],
            "device": None,
            "model": None,
        }
        try:
            folders, pending = _inventory(self.root)
            stage = "Warte auf den ersten Versuch"
            if folders:
                signature = _signature(folders)
                if self.signature != signature:
                    reviewed = _review(folders)
                    if signature != _signature(folders):
                        raise ValueError("study changed while verifying")
                    self.review, self.signature = reviewed, signature
                data.update(self.review)
                stage = "Geprüfte Messhistorie · aktueller Betrieb unbekannt"
            if pending:
                stage = "Offener Versuch · noch kein Urteil"
                data["trials"] = [
                    *data["trials"],
                    {
                        "id": f"Versuch {len(folders) + 1}",
                        "parent": data["champion"] or "offen",
                        "status": "pending",
                        "rows": [],
                        "detail": "Ergebnisse folgen nach der Prüfung aller Messbelege.",
                    },
                ]
            if folders or pending:
                last = (pending or folders)[-1]
                data["observed"] = datetime.fromtimestamp(
                    last.stat().st_mtime, timezone.utc
                ).isoformat()
            if (folders, pending) != _inventory(self.root):
                raise ValueError("trial changed during snapshot")
            data["stage"] = stage
            json.dumps(data, allow_nan=False)
        except (
            OSError,
            ValueError,
            RuntimeError,
            LookupError,
            TypeError,
            ArithmeticError,
            AttributeError,
            AssertionError,
            StopIteration,
        ):
            # Even a malformed nested journal must invalidate earlier scores.
            # Do not expose private paths, inputs or exception details to HTTP.
            self.signature = self.review = None
            data.update(
                stage="Messbelege unvollständig oder ungültig",
                trials=[],
                champion=None,
                device=None,
                model=None,
                observed=None,
            )
        return data


def server(root, port):
    observer = Observer(root)
    lock = Lock()
    page = PAGE.read_bytes()

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            if not re.fullmatch(r"(?:127\.0\.0\.1|localhost|\[::1\]):[0-9]{1,5}", self.headers.get("Host", "")):
                self.send_error(403)
                return
            path = self.path.partition("?")[0]
            if path == "/status.json":
                with lock:
                    body = json.dumps(observer.snapshot(), allow_nan=False).encode()
                mime = "application/json"
            elif path in ("/", "/index.html"):
                body, mime = page, "text/html"
            else:
                self.send_error(404)
                return
            self.send_response(200)
            self.send_header("Content-Type", mime + "; charset=utf-8")
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "frame-ancestors 'none'")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def log_message(self, *args):
            pass

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "root", type=Path, help="local study directory or unpacked trial archive"
    )
    parser.add_argument("--port", type=int, default=8765)
    args = parser.parse_args()
    with server(args.root, args.port) as httpd:
        print(f"http://127.0.0.1:{httpd.server_port}/", flush=True)
        try:
            httpd.serve_forever()
        except KeyboardInterrupt:
            pass


if __name__ == "__main__":
    main()
