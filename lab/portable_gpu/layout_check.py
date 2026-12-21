"""Require a local, isolated device check before screening a generated MMQ layout."""
from __future__ import annotations

import tempfile
from pathlib import Path

from ironmule import layout_codegen, layout_policy
from ironmule._experience_store import DIGEST, encode, sha

from . import layout_lab as lab
from . import layout_oracle, short_oracle

KIND = "cuda.generation.layout"


def _inputs(layout, tables):
    if lab._dual_layout(layout) and layout["sha256"] != layout_codegen.digest(
            tuple(layout["bits"]), short_bits=tuple(layout["short_bits"]), dual=True):
        raise ValueError("isolated check has an unbound dual MMQ header")
    workers = lab._service_workers()
    inputs = {"protocol": lab.SERVICE, "layout": layout, "fixture_sha256": sha(tables.tobytes()),
              "worker_sha256": sha(workers["stock"]), "candidate_worker_sha256": sha(workers["candidate"]),
              "headers_sha256": lab.HEADERS, "flags": list(lab.SERVICE_FLAGS)}
    if "short_bits" in layout:
        inputs["short"] = short_oracle.inputs(workers)
    return inputs


def _receipt(inputs, result, outputs):
    summary = lab._receipt(inputs, result, outputs)
    if ("short" in inputs) != ("short" in result):
        raise ValueError("missing or unexpected short MMQ evidence")
    if "short" in inputs:
        short = result["short"]
        if short["build"]["nvcc"] != result["build"]["nvcc"]:
            raise ValueError("different short MMQ compiler")
        summary["short"] = short_oracle.receipt(short, tuple(inputs["layout"]["short_bits"]), outputs,
                                                device=summary["device_evaluated"],
                                                dual=lab._dual_layout(inputs["layout"]))
    return summary


def _summary(inputs, tables, result, blobs):
    if "short" not in inputs:
        if "short" in result:
            raise ValueError("unexpected short MMQ evidence")
        return lab._summary(inputs, tables, result, blobs)
    summary = _receipt(inputs, result, {name: sha(blob) for name, blob in blobs.items()})
    regular_size = 3*layout_oracle.SLOTS*layout_oracle.ROWS*4
    regular = {name: blob[:regular_size] for name, blob in blobs.items()}
    short = {name: blob[regular_size:] for name, blob in blobs.items()}
    layout_oracle.check_numerics(regular, layout_oracle.expected(tables), summary["device_evaluated"])
    short_oracle.check_numerics(short, device=summary["device_evaluated"])
    return summary


def check_receipt(archive):
    """The independent HTTP watcher recomputes the dispatch and both control orders."""
    layout = archive["scope"]["strategy"]["layout"]
    check = archive["layout_test"]
    _, tables = layout_oracle.cases(archive["screen"]["routes"])
    inputs = _inputs(layout, tables)
    outputs = check["outputs"]
    if (not DIGEST.fullmatch(check["event"]) or encode(inputs) != encode(check["inputs"])
            or set(outputs) != {"host.f32", "device.f32"} or not all(DIGEST.fullmatch(h) for h in outputs.values())
            or encode(check["measurements"]["hardware"]) != encode(archive["scope"]["hardware"])):
        raise ValueError("unbound isolated device check")
    result = _receipt(inputs, check["measurements"], outputs)
    if not result["device_evaluated"] or encode(result) != encode(check["summary"]):
        raise ValueError("invalid isolated device evidence")


def _read(memory, row, tables, inputs):
    if (row["dependencies"] != [inputs["layout"]["parent"]]
            or encode(row["payload"]["inputs"]) != encode(inputs)
            or encode(row["payload"]["measurements"]["hardware"]) != encode(row["scope"]["hardware"])):
        raise ValueError("isolated layout check does not match this generation")
    blobs = {name: memory.read_artifact(row["id"], name) for name in row["artifacts"]}
    result = _summary(inputs, tables, row["payload"]["measurements"], blobs)
    if not result["device_evaluated"]:
        raise ValueError("offline check cannot authorize a device experiment")
    return {"event": row["id"], "outputs": row["artifacts"], "summary": result, **row["payload"]}


def verify(memory, base, archive, *, local=True):
    """Also verify every numerical value and the event link in the journal."""
    check = archive["layout_test"]
    layout = archive["scope"]["strategy"]["layout"]
    _, tables = layout_oracle.cases(archive["screen"]["routes"])
    parent = layout["parent"]
    rows = {r["id"]: r for r in memory.entries(scope=base) if r["id"] in (parent, check["event"])}
    row = rows.get(check["event"])
    if (not row or parent not in rows or row["kind"] != KIND or row["origin"] != rows[parent]["origin"]
            or local and row["imported"] or encode(_read(memory, row, tables, _inputs(layout, tables))) != encode(check)):
        raise ValueError("isolated layout evidence differs from journal")


def require(memory, tree, base, parent, routes, *, champion=None, history=None):
    """Cache only successful checks on the identical local parent, inputs and device."""
    return prepare(memory, tree, base, parent, routes, champion=champion, history=history)()


def prepare(memory, tree, base, parent, routes, *, champion=None, history=None):
    """Check now, publish only for a trial that will use this evidence."""
    layout = layout_policy.select(routes, parent, champion=champion, history=history)
    _, tables = layout_oracle.cases(routes)
    inputs = _inputs(layout, tables)
    for row in memory.entries(kind=KIND, scope=base):
        if not row["imported"] and encode(row["payload"]["inputs"]) == encode(inputs):
            cached = _read(memory, row, tables, inputs)
            return lambda: cached
    headers = lab._headers(tree)
    bits = tuple(layout["bits"])
    short_bits = tuple(layout["short_bits"]) if "short_bits" in layout else None
    dual = lab._dual_layout(layout)
    options = {"dual": True} if dual else {}
    candidate = layout_codegen.generate(headers[lab.TARGET], bits, short_bits=short_bits, **options)
    if sha(candidate) != layout["sha256"]:
        raise ValueError("isolated check generated a different layout header")
    workers = lab._service_workers()
    with tempfile.TemporaryDirectory() as work:
        work = Path(work)
        result, blobs = lab._experiment(work, tables, headers, candidate, workers, True, bits,
                                        instrumented=True, **options)
        if encode(result["hardware"]) != encode(base["hardware"]):
            raise ValueError("isolated check ran on different hardware")
        if short_bits is not None:
            if result["hardware"] is None:
                raise ValueError("device unavailable for isolated short MMQ check")
            short, frames = short_oracle.experiment(work / "short", headers, candidate, workers, result["hardware"],
                                                   short_bits, **options)
            lab._receipt(inputs, result, {name: sha(blob) for name, blob in blobs.items()})
            short_oracle.receipt(short, short_bits, {name: sha(blob) for name, blob in frames.items()},
                                 device=True, dual=dual)
            # Give the journal and bundle the same two artifact names as older
            # checks. Each artifact's digest commits to both frames in order.
            blobs = {name: blob + frames[name] for name, blob in blobs.items()}
            outputs = {name: sha(blob) for name, blob in blobs.items()}
            for run in (result, short):
                for period in run["periods"]:
                    for arm in period:
                        arm["outputs"] = outputs
            result["short"] = short
    summary = _summary(inputs, tables, result, blobs)
    if not summary["device_evaluated"]:
        raise ValueError("device unavailable for isolated check")
    payload = {"inputs": inputs, "measurements": result}

    def publish():
        key = memory.append(KIND, base, payload, artifacts=blobs, dependencies=[parent])
        return {"event": key, "outputs": {k: sha(v) for k, v in blobs.items()}, "summary": summary, **payload}

    return publish
