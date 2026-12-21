"""Offline fault injection at the one-shot provider and journal boundary."""
from __future__ import annotations

import json
import os
import subprocess
import sys
from datetime import datetime

import pytest

from lab.rp import bounded


class Provider:
    def __init__(self, path):
        self.path = path
        self.start = bounded.END - 6 * 3600
        self.elapsed = 0
        self.pods = []
        self.quote = {"price": .72, "clientBalance": 20, "currentSpendPerHr": 0}
        self.created = []
        self.killed = []
        self.ack = {}
        self.readback = {}

    def snapshot(self):
        return {**self.quote, "pods": [{**pod, **self.readback} for pod in self.pods]}

    def create(self, request):
        pending = json.loads(self.path.read_bytes())["pod"]
        assert pending["name"] == request["name"]
        assert pending["id"] is None and pending["reserved_cents"] == 143
        self.created.append(request)
        pod = {**request, "id": "owned", "cost": .72, "status": "PROVISIONING", "env": {"private": "omit-this"},
               "disk": 80, "mounts": {"network": []}}
        self.pods.append(pod)
        return {**pod, **self.ack}

    def terminate(self, identifier):
        self.killed.append(identifier)
        self.pods[:] = [p for p in self.pods if p["id"] != identifier]

    def sleep(self, duration):
        self.elapsed += duration

    def run(self, fn=bounded.lease):
        return fn(self.path, self, now=lambda: self.start + self.elapsed, sleep=self.sleep)


@pytest.fixture
def provider(tmp_path):
    path = tmp_path / "ledger.json"
    path.write_text('{"spent":10.3641,"pods":[{"usd":10.364,"gpu":"older"}],"pod":null}')
    return Provider(path)


def test_nonblocking_lock_provider_lifecycle_and_conservative_journal(provider):
    with provider.run() as job:
        request, = provider.created
        assert request["restarts"] == {"policy": "NEVER", "terminateOnExit": True}
        assert request["gpu"] == {"id": "NVIDIA A40", "count": 1}
        assert request["cloud"] == "SECURE" and not request["startSsh"] and not request["startJupyter"]
        assert request["name"] == job.name
        assert datetime.fromisoformat(request["stopAt"]).timestamp() == job.stop_at == provider.start + 5100
        assert job.deadline == job.stop_at - 300
        with pytest.raises(BlockingIOError), provider.run():
            pytest.fail("duplicate launch")
        with pytest.raises(BlockingIOError):
            provider.run(bounded.reconcile)
        assert "omit-this" not in provider.path.read_text()
        provider.sleep(600)
    assert provider.killed == ["owned"] and not provider.pods
    ledger = json.loads(provider.path.read_bytes())
    assert ledger["pod"] is None and ledger["pods"][0] == {"usd": 10.364, "gpu": "older"}
    # Round the previous spend up to 10.37, and (600 + 2 + 60) * 0.77 / 3600 up to 0.15.
    assert ledger["pods"][-1]["usd"] == .15 and ledger["spent"] == 10.52
    assert "omit-this" not in provider.path.read_text() and provider.path.stat().st_mode & 0o077 == 0
    provider.run(bounded.reconcile)
    assert json.loads(provider.path.read_bytes()) == ledger


@pytest.mark.parametrize("raw", [None, "{}", '{"pods":[],"spent":0,"spent":0}', '{"spent":42.07001,"pods":[]}',
                                 '{"spent":true,"pods":[]}', '{"spent":NaN,"pods":[]}', '{"spent":0,"pods":[{}]}',
                                 '{"spent":0,"pods":[{"usd":1}]}', '{"spent":0,"pods":[],"pod":{}}'])
def test_no_create_when_ledger_is_uncertain_or_exceeds_budget(provider, raw):
    if raw is None:
        provider.path.unlink()
    else:
        provider.path.write_text(raw)
    with pytest.raises(ValueError), provider.run():
        pytest.fail("unsafe lease")
    assert not provider.created and not provider.killed


def test_account_price_and_deadline_block_even_with_ledger_room(provider):
    for field, value in [("price", 0), ("price", .90001), ("price", float("inf")), ("clientBalance", 1.429),
                         ("currentSpendPerHr", .01), ("currentSpendPerHr", None)]:
        old = provider.quote[field]
        provider.quote[field] = value
        with pytest.raises(ValueError), provider.run():
            pytest.fail("bad quote")
        provider.quote[field] = old
    provider.pods.append({"id": "unrelated"})
    with pytest.raises(ValueError), provider.run():
        pytest.fail("existing resource")
    provider.pods.clear()
    provider.start = bounded.END - 5100
    with pytest.raises(ValueError), provider.run():
        pytest.fail("late experiment")
    assert not provider.created and not provider.killed


@pytest.mark.parametrize("response", ["ack", "readback"])
@pytest.mark.parametrize("fault", [{"stopAt": None}, {"stopAt": "2026-12-19T09:00:00+00:00"}, {"cost": .9001},
                                   {"restarts": {"policy": "NEVER", "terminateOnExit": False}},
                                   {"restarts": {"policy": "ALWAYS", "terminateOnExit": True}},
                                   {"gpu": {"id": "NVIDIA A40", "count": 2}}, {"status": "ERROR"},
                                   {"mounts": {"persistent": {"size": 80}}}, {"disk": 81},
                                   {"disk": True}, {"disk": 80.0}])
def test_unsafe_create_or_readback_is_terminated_without_work(provider, response, fault):
    setattr(provider, response, fault)
    with pytest.raises(ValueError), provider.run():
        pytest.fail("unsafe response")
    assert len(provider.created) == 1 and provider.killed == ["owned"]
    assert json.loads(provider.path.read_bytes())["pod"] is None


@pytest.mark.parametrize("key", ["mounts", "disk"])
def test_missing_storage_confirmation_terminates_the_reserved_pod(provider, monkeypatch, key):
    create = provider.create

    def incomplete(request):
        reply = create(request)
        del reply[key]
        return reply

    monkeypatch.setattr(provider, "create", incomplete)
    with pytest.raises(ValueError, match="storage"), provider.run():
        pytest.fail("unknown storage cost")
    assert provider.killed == ["owned"]
    assert json.loads(provider.path.read_bytes())["pod"] is None


def test_ambiguous_creation_reconciles_only_the_reserved_name(provider, monkeypatch):
    create = provider.create

    def lost_reply(request):
        create(request)
        provider.pods.append({"name": "foreign", "id": "unrelated"})
        raise TimeoutError

    monkeypatch.setattr(provider, "create", lost_reply)
    with pytest.raises(RuntimeError, match="blocked"), provider.run():
        pytest.fail("uncertain create")
    assert provider.killed == ["owned"] and len(provider.created) == 1
    assert provider.pods == [{"name": "foreign", "id": "unrelated"}]
    with pytest.raises(ValueError, match="outstanding"), provider.run():
        pytest.fail("repeated ambiguous create")
    provider.pods.clear()
    provider.run(bounded.reconcile)
    assert len(json.loads(provider.path.read_bytes())["pods"]) == 2
    assert provider.killed == ["owned"]


def test_absent_create_reply_and_unknown_id_never_clear_the_reservation(provider, monkeypatch):
    def missing(request):
        provider.created.append(request)
        raise TimeoutError

    monkeypatch.setattr(provider, "create", missing)
    with pytest.raises(RuntimeError, match="blocked"), provider.run():
        pytest.fail("premature grant")
    with pytest.raises(RuntimeError, match="blocked"):
        provider.run(bounded.reconcile)
    with pytest.raises(ValueError), provider.run():
        pytest.fail("duplicate deployment")
    assert len(provider.created) == 1 and not provider.killed
    provider.pods = [{"id": "late", "name": provider.created[0]["name"], "cost": .75}]
    provider.run(bounded.reconcile)
    assert provider.killed == ["late"] and not provider.pods


def test_lost_termination_reply_is_verified_without_another_delete(provider, monkeypatch):
    terminate = provider.terminate

    def lost_reply(identifier):
        terminate(identifier)
        raise TimeoutError

    monkeypatch.setattr(provider, "terminate", lost_reply)
    with pytest.raises(KeyboardInterrupt), provider.run():
        raise KeyboardInterrupt
    assert provider.killed == ["owned"] and not provider.pods
    assert json.loads(provider.path.read_bytes())["pod"] is None


def test_cancellation_and_stale_billing_block_reuse_until_verified(provider):
    with pytest.raises(RuntimeError, match="blocked"), provider.run():
        provider.quote["currentSpendPerHr"] = .1
        raise KeyboardInterrupt
    assert provider.killed == ["owned"] and not provider.pods
    provider.quote["currentSpendPerHr"] = 0
    provider.run(bounded.reconcile)
    assert json.loads(provider.path.read_bytes())["pod"] is None


def test_ungraceful_process_death_requires_reconciliation_by_both_id_and_name(provider):
    # Simulate abrupt loss of the process after persisting the verified reservation.
    helper = """
from lab.rp.bounded import lease
import os,sys
class P:
    pods=[]
    def snapshot(self):
        return dict(pods=self.pods,currentSpendPerHr=0,clientBalance=20,price=.8)
    def create(self,request):
        pod=dict(request,id='owned',status='RUNNING',cost=.8,mounts={},disk=80)
        self.pods.append(pod)
        return pod
with lease(sys.argv[1],P(),now=lambda:int(sys.argv[2])):
    os._exit(27)
"""
    result = subprocess.run([sys.executable, "-c", helper, str(provider.path), str(provider.start)],
                            env={"PYTHONDONTWRITEBYTECODE": "1", "PATH": os.defpath}, timeout=10, check=False)
    assert result.returncode == 27
    with pytest.raises(ValueError, match="outstanding"), provider.run():
        pytest.fail("new launch before cleanup")
    name = json.loads(provider.path.read_bytes())["pod"]["name"]
    provider.pods = [{"id": "foreign", "name": name, "cost": .8}]
    with pytest.raises(RuntimeError, match="blocked"):
        provider.run(bounded.reconcile)
    assert not provider.killed
    provider.pods[0]["id"] = "owned"
    provider.run(bounded.reconcile)
    provider.run(bounded.reconcile)
    assert provider.killed == ["owned"]
    assert len(json.loads(provider.path.read_bytes())["pods"]) == 2
