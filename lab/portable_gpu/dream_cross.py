"""One causal contrast, chosen from the prior sealed first-token diagnosis."""

from ironmule._experience_store import encode, sha

from . import dream_noise_http as sealed
from . import dream_ready as p

ABORT = "d0b5622c4287e1909c9511994ffd645afab4aba847f7cdb823832a89eba34fc8"

need = p.need
PARENT = "a737bfba3f25cb47d1749796dba7164701d7f0ad101760806dcb3a73ce1058f6"
DENY = dict(p.DENY, repeat=False, change_watcher=False, rank_change=False)
# The two eligible panels use different inputs. Endpoints A and X are
# repeated stock controls. Counterbalance which intervention runs first.
BLOCKS = (
    ("fit", 0, "AEJTX"),
    ("width", 0, "JT"),
    ("fit", 1, "XTJEA"),
    ("transfer", 1, "XJETA"),
    ("slot", 1, "TJ"),
    ("transfer", 0, "ATEJX"),
)


def task(n, width):
    need(type(n) is int and 0 <= n < 37 and width in (26, 55), "task index")
    # Keep the successful enrollment family, use new numbers and records.
    base = p.task("repeat", n % 9 + 1, width, 5)
    value = str(41728 + 127 * n)
    prompt = base.prompt.replace(base.expected, value)
    return p.trace.prompts.Task(f"{n + 110}.{width}.5", prompt, value, p.LIMIT)


def enrollment():
    # 12 long and four short per panel. Another five short for the
    # negative controls. Width mismatch requires 4+9 distinct short inputs.
    tasks = [task(i, 55 if i < 24 else 26) for i in range(37)]
    prior = {t.prompt for t in p.panel("repeat", range(1, 10))}
    need(
        len({t.expected for t in tasks}) == len(tasks)
        and len({t.prompt for t in tasks} - prior) == len(tasks),
        "repeated prompt",
    )
    return tasks


def panel(name, reverse):
    need(name in ("fit", "transfer", "width", "slot") and reverse in (0, 1), "load")
    items = enrollment()
    i = 12 if name == "transfer" else 0
    j = 28 if name == "transfer" else 24
    short = 3 if name == "slot" else 4
    first = items[j : j + short] + items[i : i + 7 - short]
    rest = items[i + 3 : i + 12] if name in ("fit", "transfer") else items[28:37]
    if reverse:
        first.reverse()
        rest.reverse()
    need(len({t.prompt for t in first + rest}) == 16, "wave overlap")
    return first + rest


def record(db, kind):
    rows = list(db.entries(kind="cross." + kind))
    need(len(rows) <= 1 and all(not row["imported"] for row in rows), "history")
    return rows[0] if rows else None


def scope(*names):
    return {
        f: sha((p.ROOT / f).read_bytes())
        for f in ("dream_cross.py", *("dream_cross_" + k + ".py" for k in names))
    }


def design(db):
    item = p.record(db, "decision")
    need(item and sha(encode(item["payload"])) == PARENT, "parent changed")
    decision = item["payload"]
    overlap = decision["overlap"]
    need(
        decision["next"] == "trace_engine_without_changing_order"
        and overlap["next_question"] == "earlier_admission_during_prefills"
        and overlap["majority_peer_overlap"]
        and not any(decision[k] for k in DENY)
        and not decision["checks"]["late_increases_dispatch_to_admit"]["survived"],
        "no supported question",
    )
    abort = record(db, "abort")
    need(
        abort
        and abort["payload"]["next"] == "bind_initial_fifo_before_launch"
        and not abort["payload"]["use_for_training"],
        "missing aborted study",
    )
    return abort["id"], {
        "recovery_from": ABORT,
        "initial_barrier": "first_seven_enqueued",
        "max_barrier_seconds": 5,
        "parent": PARENT,
        "question": overlap["next_question"],
        "trial": scope("transport", "trial"),
        "reference": p.identity(enrollment()),
        "schedule": [[n, d, arms, p.identity(panel(n, d))] for n, d, arms in BLOCKS],
        "max_block_ns": 60_000_000_000,
        "max_attempts": 1,
        "stop": "any_inexact_reference_or_wave",
        "forecast": {
            "staging_reduces_queue": True,
            "cross_advances_first_follower": True,
            "pair_saves_one_prompt_call": True,
            "pair_delays_last_leader": True,
        },
        "fit_before_transfer": True,
        **DENY,
    }


def save(db, stage, scope, payload, deps, files=None):
    files = files or {}
    row = record(db, stage)
    if row is None:
        db.append("cross." + stage, scope, payload, dependencies=deps, artifacts=files)
        row = record(db, stage)
    need(
        encode(row["scope"]) == encode(scope)
        and row["dependencies"] == deps
        and encode(row["payload"]) == encode(payload)
        and set(row["artifacts"]) == set(files)
        and all(db.read_artifact(row["id"], k) == v for k, v in files.items()),
        "changed " + stage,
    )
    return row["id"]


def history(db, *, restore=False):
    parent = p.record(db, "decision")
    need(parent and sha(encode(parent["payload"])) == PARENT, "parent drift")
    doc = sealed.read("epyc-cross-abort", ABORT)
    a, old = doc["abort"], doc["plan"]
    need(
        (restore or record(db, "claim"))
        and old["parent"] == PARENT
        and a["trial"] == sha(encode(old))
        and a["complete_receipts"] == 0
        and a["root"] == "poll_or_occupancy_unproven"
        and a["use_for_training"] is False
        and not any(a[k] for k in DENY)
        and old["reference"] != p.identity(enrollment()),
        "aborted trial",
    )
    receipt = save(db, "claim", old["trial"], old, [parent["id"]])
    save(
        db,
        "abort",
        {"receipt": ABORT},
        a,
        [receipt],
        {"abort.json": encode(doc) + b"\n"},
    )
    db.verify()
