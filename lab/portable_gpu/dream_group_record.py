"""Write a verified pair of research records in a single transaction.

An interrupted writer can leave neither record or both. A caller that lost
the acknowledgement may submit the same checkpoint and lesson again. Only
the exact pair at that checkpoint is accepted. No serving keys or activation.
"""

from ironmule import _experience_store as store
from ironmule.experience_recovery import recover_interrupted

from . import dream_recall as replay
from .dream_match import need

encode = store.encode


def _insert(conn, origin, stage, scope, payload, dependencies, files):
    pins = {k: store.sha(data) for k, data in files.items()}
    row = store.body(origin, "cold." + stage, scope, payload, pins, dependencies)
    return store.put(
        conn, encode(row), {pins[k]: data for k, data in files.items()}, imported=False
    )


def _assert_tip(conn, origin, checkpoint, prior):
    """Lock out a writer between replay and insertion, including other clients."""
    need(
        encode(store.check(conn, origin)) == encode(checkpoint),
        "study advanced during replay",
    )
    rows = store.scan(conn, origin)
    need(rows[-2:] == prior, "wrong local predecessor")


def _commit(db, study, checkpoint, prior, data, result):
    scope = study.p.scope(*study.MODULES) | study.OTHER
    links = [prior[1]["id"], prior[0]["id"]]
    description = {"pins": study.PINS, "inputs": study.INPUTS, **study.p.plan.DENY}
    with store.session(db.root, write=True) as (conn, origin):
        _assert_tip(conn, origin, checkpoint, prior)
        evidence = _insert(
            conn, origin, study.NAME + "_evidence", scope, description, links, data
        )
        lesson = _insert(
            conn, origin, study.NAME + "_lesson", scope, result, [evidence, *links], {}
        )
        after = store.check(conn, origin)
        rows = store.scan(conn, origin)
        need(
            after["entries"] == checkpoint["entries"] + 2
            and [r["id"] for r in rows[-2:]] == [evidence, lesson]
            and not any(r["imported"] for r in rows[-2:]),
            "ambiguous insertion",
        )
    return after


def _retry(db, rows, checkpoint):
    with store.session(db.root) as (conn, origin):
        count = len(rows) - 2
        head = conn.execute(
            "SELECT chain FROM records WHERE seq=?", (count,)
        ).fetchone()
        need(head and count >= 4, "incomplete retry")
        prefix = {
            "version": store.VERSION,
            "origin": origin,
            "head": head[0],
            "entries": count,
            "artifacts": len({k for r in rows[:-2] for k in r["artifacts"].values()}),
        }
        need(encode(prefix) == encode(checkpoint), "stale or foreign checkpoint")


def remember(study, root, folder, *, checkpoint, lesson):
    """The trusted operator supplies both immutable digests independently."""
    raw = study.read(folder)
    need(
        {name: store.sha(data) for name, data in raw.items()}
        == study.PINS | study.INPUTS,
        "unbound grouped evidence",
    )
    candidate = replay._advice(study, raw, lesson)
    need(
        study.NAME != study.FROM == study.prior.NAME
        and not study.PINS.keys() & study.INPUTS.keys(),
        "aliased study",
    )
    need(
        all((root / "experience" / k).is_file() for k in (store.KEY, store.DB)),
        "missing baseline",
    )
    recover_interrupted(root / "experience", checkpoint)
    with study.p.locked(root) as db:
        head = db.verify()
        rows = list(db.entries())
        if encode(head) == encode(checkpoint):
            need(
                not any(
                    row["kind"]
                    in {
                        "cold." + study.NAME + "_evidence",
                        "cold." + study.NAME + "_lesson",
                    }
                    for row in rows
                ),
                "duplicate stage",
            )
            earlier, parent = replay._prove(db, study.prior, rows, study.PARENT)
            need(
                raw[study.PREDECESSOR] == encode(parent) + b"\n"
                and all(raw[k] == earlier[k] for k in study.INPUTS),
                "inconsistent inherited bytes",
            )
            head = _commit(db, study, checkpoint, rows[-2:], raw, candidate)
            rows = list(db.entries())
        else:
            _retry(db, rows, checkpoint)
        retrieved, result = replay._prove(db, study, rows, lesson)
        need(
            encode(head) == encode(db.verify())
            and raw == retrieved
            and encode(candidate) == encode(result),
            "different stored research result",
        )
    return result
