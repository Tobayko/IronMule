"""Frozen CPU observer crossover with a separate native control library."""

import sys

from . import dream_ledger450_worker as probe
from .dream_match import need

CASES = (
    (55, 55),
    (55, 26),
    (26, 26),
    (55, 55, 26, 26),
    (55, 55, 26, 26, 31, 31, 35, 55),
    (26, 26, 27, 30, 30, 30, 31, 31, 31, 31, 35, 55, 55, 55, 55, 55),
    (149, 149),
    (64, 64),
    (55, 55),
    (65, 65),
    (17, 37),
    (31, 31),
    (26, 55),
    (55, 55),
    (79, 19, 79, 115),
    (43, 35, 43, 59, 61, 24, 107, 24, 59, 52, 61, 35, 66, 33, 33, 52),
)
PARTS = ((0, 1, 2, 3), (4, 6), (5,), (7, 8, 9, 10), (11, 12, 13, 14), (15,))
CYCLES = 2
PRE = ("stock", "baseline", "checked", "observer")


def prompt(tok, i, sizes):
    out = []
    for j, n in enumerate(sizes):
        code = 165104 + 31 * i + j
        lines = []
        for k in range(20):
            m = (37 * i + 9 * j + 23 * k) % 229
            block = (
                (
                    f"Work order {code} at hour {k}. Compare the {m} items returned to the local station with Monday's forecast.",
                    f"Mesure {code} au jour {k}, avec {m} échantillons. Dans quel ordre effectuer les contrôles de pression ?",
                    f"Beleg {code} für Lager {m}. In Woche {k} soll der Bestand aus den Listen verglichen werden.",
                    f"Parte {code} del equipo {m}. Resume las notas del turno {k} e indica las tareas pendientes.",
                    f"Route {code} traverses {m} lanes. Give the coordinates at point {k} rounded to two decimals.",
                )
                if i < 9
                else (
                    f"Zug {code} hält am Bahnsteig {k} mit {m} Plätzen. Wie ist die Lage laut dem letzten Fahrplan?",
                    f"Exercise {code}. At {m} degrees, determine the change in density for flask {k} from the calibration data.",
                    f"Opera {code}, scena {k}. Descrivere il contesto e riassumere il ruolo delle {m} comparse.",
                    f"Numéro {code}. La carte au chapitre {k} donne une distance de {m} milles. Calculer le temps restant.",
                )
            )
            lines.append(block[(i + 2 * j + k // 3) % len(block)])
        out.append(tok.encode(" ".join(lines), add_special_tokens=False)[:n])
    return out


def order(tag, i, cycle):
    modes = ["both", "bundle"]
    if (i + cycle) % 2:
        modes.reverse()
    if tag == "stock":
        return [("off", False)]
    if tag == "baseline":
        return [("capture", False), *((m, False) for m in modes)]
    if tag == "checked":
        return [(m, True) for m in modes]
    if tag == "observer":
        return [(m, enabled) for m in modes for enabled in (False, True)]
    need(tag == "timed", "unknown panel")
    return [
        (m, active)
        for m in modes
        for active in (False, True, False, True, False, False)
    ]


def run(binary, stage, index):
    cycle, part = divmod(index, len(PARTS))
    need(
        0 <= index
        and ((cycle == 0 and stage in PRE) or (stage == "timed" and cycle < CYCLES)),
        "unknown task",
    )
    need(
        binary == probe.PIN["observer" if stage == "timed" else stage],
        "invalid library",
    )
    return probe.panel(
        binary,
        stage,
        index,
        CASES,
        PARTS[part],
        lambda i: order(stage, i, cycle),
        prompt,
        stage in ("checked", "observer", "timed"),
    )


if __name__ == "__main__":
    probe.emit(run(sys.argv[1], sys.argv[2], int(sys.argv[3])))
