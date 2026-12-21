"""The local observer may report independently replayed history, never grant permission."""
import json
from http.client import HTTPConnection
from threading import Thread

from test_generation_bundle import _trial
from test_paired_watch import archive  # noqa: F401

from lab.portable_gpu import dashboard


def test_regrade_cache_pending_and_post_verification_corruption(tmp_path, archive, monkeypatch):  # noqa: F811
    root = tmp_path / "study"
    _trial(root, archive)
    (root / "status.json").unlink()  # a live study need not have an exported status
    (root / "1/server.log").write_text("private-body")
    observer = dashboard.Observer(root)
    data = observer.snapshot()
    assert data["running"] is None and data["champion"] == "G1" and data["budget"] is None
    trial, = data["trials"]
    assert trial["matched"] == trial["total"] == 636 and trial["status"] == "pass"
    checked = json.loads((root / "1/verdict.json").read_bytes())
    for row, verified in zip(trial["rows"], checked["rounds"], strict=True):
        assert row["order"] == verified["order"].replace(",", "/")
        for field, metric, select in (("ttft", "ttft_p50_ms", min), ("p95", "ttft_p95_ms", min),
                                      ("throughput", "output_tps", max)):
            scores = verified["performance"]["aggregate"][metric]
            assert row[field] == [select(scores["A"], scores["AA"]), scores["candidate"]]
    pending = root / "pending-2"
    pending.mkdir()
    (pending / "verdict.json").write_text('{"passed":true,"secret":"private-body"}')
    with monkeypatch.context() as m:
        m.setattr(dashboard, "_review", lambda _: (_ for _ in ()).throw(AssertionError("repeated expensive replay")))
        next_view = observer.snapshot()
    assert next_view["champion"] == "G1" and next_view["trials"][1]["rows"] == []
    assert "private-body" not in json.dumps(next_view)
    assert not (root / "status.json").exists()
    arm = root / "1/0-AA.json"
    good = arm.read_bytes()
    arm.write_bytes(b"X" + good[1:])
    broken = observer.snapshot()
    assert not broken["trials"] and broken["champion"] is None and "ungültig" in broken["stage"]
    arm.write_bytes(good)
    assert observer.snapshot()["champion"] == "G1"
    (root / "pending-3").mkdir()
    assert observer.snapshot()["champion"] is None


def test_only_loopback_view_and_summary(tmp_path):
    (tmp_path / "server.log").write_text("private-body")
    with dashboard.server(tmp_path, 0) as server:
        assert server.server_address[0] == "127.0.0.1"
        thread = Thread(target=server.serve_forever)
        thread.start()
        try:
            for path, code in (("/", 200), ("/status.json?123", 200), ("/server.log", 404),
                               ("/../server.log", 404), ("/status.json", 403), ("/", 501)):
                with_http = HTTPConnection(*server.server_address, timeout=5)
                try:
                    headers = {"Host": "outside.invalid"} if code == 403 else {}
                    with_http.request("POST" if code == 501 else "GET", path, headers=headers)
                    reply = with_http.getresponse()
                    assert reply.status == code
                    body = reply.read()
                    assert b"private-body" not in body
                    if code == 200:
                        assert reply.getheader("Cache-Control") == "no-store"
                    if path == "/status.json?123":
                        assert not json.loads(body)["trials"]
                finally:
                    with_http.close()
        finally:
            server.shutdown()
            thread.join(3)
