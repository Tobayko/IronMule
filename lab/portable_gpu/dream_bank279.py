"""Use the unmodified SM86 address expressions inside a bounded host replay."""

from ironmule._experience_store import encode

from . import dream_bank277 as change
from . import dream_bank278 as inputs
from .dream_match import need

cuda = change.generated
search = cuda.search


def header(solver, observations, proposal):
    need(encode(proposal) == encode(change.propose(*observations)), "wrong reuse")
    lines = [f"constexpr int cases = {inputs.CASES};", "#define IM275_FN static inline"]
    for arm in search.ARMS[1:]:
        extent = search.layout(arm)["shared_bytes"] // 4 - search.HEADER
        lines.append(f"struct {arm} {{ static constexpr int words = {extent};")
        lines.append(cuda.addresses(arm, solver))
        lines.append("};")
    lines.append("#undef IM275_FN")
    for axis in ("row", "column"):
        for field in ("read", "use"):
            values = ",".join(str(v) for v in proposal[axis][field])
            lines.append(f"constexpr int {axis}_{field}[] = {{{values}}};")
    return ("\n".join(lines) + "\n").encode()
