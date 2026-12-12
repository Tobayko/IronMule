"""AM1 v2 bindings. Only the exact library that owns the llama_context can interpret an output row."""
from __future__ import annotations

import ctypes as C
import os

_Callback = C.CFUNCTYPE(None, C.c_int32, C.c_int32)


class NativeArgmax:
    def __init__(self, lib):
        version = lib.ironmule_argmax_only_version
        version.argtypes, version.restype = [], C.c_int
        if version() != 2:
            # AM1 v1 puts a float token ID in the first logit. An ordinary
            # fallback row can have the same first value, including exactly 0.
            raise ValueError("per-row argmax status unavailable")
        self.enable = lib.ironmule_set_argmax_only
        self.enable.argtypes, self.enable.restype = [C.c_int], None
        self.token = lib.ironmule_get_argmax_token
        self.token.argtypes, self.token.restype = [C.c_void_p, C.c_int32], C.c_int32
        self.subscribe = getattr(lib, "ironmule_set_argmax_callback", None)
        if self.subscribe is not None:
            self.subscribe.argtypes, self.subscribe.restype = [_Callback], None

    def decode(self, fn, ctx, batch, notify):
        """Install the callback for one synchronous native call on this thread only."""
        error = None
        callback = None
        if notify is not None and self.subscribe is not None:
            def receive(row, token):
                nonlocal error
                if error is None:
                    try:
                        notify(row, token)
                    except BaseException as exc:
                        # ctypes otherwise prints and swallows exceptions crossing the C boundary.
                        error = exc

            callback = _Callback(receive)
            self.subscribe(callback)
        try:
            self.enable(1)
            try:
                status = fn(ctx, batch)
            finally:
                self.enable(0)
        finally:
            if callback is not None:
                self.subscribe(_Callback())  # NULL, before the Python callback can be collected
        if error is not None:
            raise error
        return status


def load(bindings):
    if os.environ.get("IRONMULE_ARGMAX", "1") == "0":
        return None
    try:
        lib = getattr(bindings, "llama_cpp", bindings)._lib
        return NativeArgmax(lib)
    except (AttributeError, OSError, TypeError, ValueError):
        return None
