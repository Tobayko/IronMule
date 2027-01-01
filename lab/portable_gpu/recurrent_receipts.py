"""Data-only copies for reproducible replay without shipping GGUF weights.

Collection always tokenizes and grades using the real, pinned model. The
offline reader looks up those exact calls in an externally pinned record.
Replaying that record is an integrity and analysis check, not new inference.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ironmule._experience_store import encode, sha

from . import recurrent_panel as p


def check_model(path):
    with Path(path).open("rb") as f:
        p.require(hashlib.file_digest(f, "sha256").hexdigest() == p.trace.probe.MODEL, "tokenizer model")


def document(path, limit, pin=None):
    """Check bounded canonical bytes before allowing them to influence training."""
    path = Path(path)
    p.require(not path.is_symlink() and path.is_file() and 0 < path.stat().st_size <= limit, "receipt")
    raw = path.read_bytes()
    p.require(pin is None or sha(raw) == pin, "archive digest")
    value = json.loads(raw)
    p.require(type(value) is dict and encode(value) == raw, "receipt encoding")
    return value


def members(root, count):
    """Only for collection from local worker output. No path is taken from a payload."""
    files = list(Path(root).iterdir())
    p.require(len(files) == count and all(f.suffix == ".json" for f in files), "study membership")
    return {f.name: document(f, 1 << 20) for f in files}


class Tape:
    """Capture tokenization during verification, or consume the frozen transcript."""

    def __init__(self, *, tokenizer=None, record=None):
        p.require((tokenizer is None) != (record is None), "tokenizer source")
        self._tok = tokenizer
        self._record = record
        self.n_vocab = tokenizer.n_vocab if tokenizer is not None else record["vocabulary"]
        self.eos_token_ids = frozenset(tokenizer.eos_token_ids if tokenizer is not None else record["eos"])
        self.trace = {"model": p.trace.probe.MODEL, "vocabulary": self.n_vocab, "eos": sorted(self.eos_token_ids),
                      "encode": {}, "decode": {}}
        p.require(self.n_vocab == 248320 and self.eos_token_ids and
                  all(type(i) is int and 0 <= i < self.n_vocab for i in self.eos_token_ids), "tokenizer scope")

    def _lookup(self, kind, query, get):
        key = sha(encode(query))
        if self._tok is not None:
            value = get()
        else:
            p.require(key in self._record[kind], "unseen tokenizer query")
            value = self._record[kind][key]
        known = self.trace[kind].setdefault(key, value)
        p.require(encode(known) == encode(value), "inconsistent tokenization")
        return value

    def apply_chat_template(self, messages, **options):
        ids = self._lookup("encode", [messages, options], lambda: self._tok.apply_chat_template(messages, **options))
        p.require(type(ids) is list and 0 < len(ids) <= 1024
                  and all(type(i) is int and 0 <= i < self.n_vocab for i in ids), "prompt tokens")
        return list(ids)

    def decode(self, ids):
        value = self._lookup("decode", ids, lambda: self._tok.decode(ids))
        p.require(type(value) is str, "answer")
        return value

    def finish(self):
        if self._record is not None:
            p.require(encode(self.trace) == encode(self._record), "unused or foreign tokenization")
        return self.trace


def verify(bundle, digest, assess, tokenizer=None):
    p.require(sha(encode(bundle)) == digest and set(bundle) == {"transcript", "observations"}, "bundle")
    reader = Tape(record=bundle["transcript"]) if tokenizer is None else Tape(tokenizer=tokenizer)
    results = assess(bundle["observations"], reader)
    p.require(encode(reader.finish()) == encode(bundle["transcript"]), "tokenizer changed")
    return results


def collect(records, tokenizer, assess):
    """Require the complete physical run to pass replay before emitting a receipt."""
    tape = Tape(tokenizer=tokenizer)
    live = assess(records, tape)
    bundle = {"transcript": tape.finish(), "observations": records}
    digest = sha(encode(bundle))
    replay = verify(bundle, digest, assess)
    p.require(encode(live) == encode(replay), "offline results disagree")
    return bundle, live
