"""One fixed intervention on virtual CPU placement in a private GGML graph."""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_ggml161_build as build
from . import dream_ggml162 as trace
from .dream_match import need
from .dream_native_cpu import inject

# Same lead in each contrast, different helper. Each undirected cross pair once.
PAIRS = ((0, 1), (0, 2), (1, 0), (1, 3), (2, 3), (2, 1), (3, 2), (3, 0))
CASES = ((16601, 110, 256), (16607, 110, 32), (16613, 93, 256), (16619, 121, 32))
ORDERS = ("A-B-AA", "B-A-AA")


def blocks(index):
    for j in range(4):
        lead = (j + index) % 4
        for offset in range(2):
            direction = (lead + index + offset) % 2
            arms = (0, 1, 0) if direction == 0 else (1, 0, 0)
            yield lead, ORDERS[direction], "".join(chr(65 + 2 * lead + i) for i in arms)


def plan(stage):
    phase = {"stock": 0, "check": 2, "lifecycle": 4, "run": 3}[stage]
    for i, (seed, n, count) in enumerate(CASES):
        if not phase:
            sequence = "A"
        elif phase == 4:
            sequence = "HGFEDCBA"
        elif phase == 2:
            sequence = "ABCDEFGH"
        else:
            sequence = "".join(a * 2 for _, _, letters in blocks(i) for a in letters)
        yield seed, n, phase, count, sequence


def schedule(stage):
    return "".join(
        f"{seed} {n} {phase} {count} {seq}\n"
        for seed, n, phase, count, seq in plan(stage)
    ).encode()


def source(lifecycle=True):
    """Only alter the experiment coordinator. Reuse the pinned evaluation object."""
    raw = Path(__file__).with_name("dream_ggml161.cpp").read_bytes()
    need(sha(raw) == build.SOURCES["main.cpp"], "changed driver")
    src = inject(
        raw.decode(),
        "Team() {\n        cpu_set_t allowed;",
        "cpu_set_t allowed;\n    Team() {",
    )
    body = """
    void place(int index) {
        constexpr int options[][2]={TABLE};
        check(index>=0 && index<8,"placement");
        for (int i=0;i<2;++i){
            cpu[i]=options[index][i];
            check(CPU_ISSET(cpu[i], &allowed),"outside affinity");
        }
        #pragma omp parallel num_threads(2)
        {
            int lane=omp_get_thread_num();
            check(omp_get_num_threads()==2 && lane<2 && gettid()==tid[lane],"persistent workers");
            cpu_set_t set;
            CPU_ZERO(&set); CPU_SET(cpu[lane],&set);
            check(sched_setaffinity(0,sizeof(set),&set)==0,"placement bind");
            CPU_ZERO(&set);
            check(sched_getaffinity(0,sizeof(set),&set)==0 && CPU_COUNT(&set)==1 &&
                  CPU_ISSET(cpu[lane],&set) && sched_getcpu()==cpu[lane],"verify placement");
        }
    }
""".replace("TABLE", ",".join(f"{{{a},{b}}}" for a, b in PAIRS))
    end = "};\n\nstruct Weights"
    src = inject(src, end, body + end)
    for old, new in [
        ("int phase, const char", "int phase, int count, const char"),
        ("check(n>=4", 'check(count==32 || count==256,"expert set");\n    check(n>=4'),
        ("(start+31*t)%256", "(start+31*t)%count"),
        ("int seed,n,phase;", "int seed,n,phase,count;"),
        (
            '"%d%d%d%79s",&seed,&n,&phase,arms)==4',
            '"%d%d%d%d%79s",&seed,&n,&phase,&count,arms)==5',
        ),
        ("team,seed,n,phase,arms", "team,seed,n,phase,count,arms"),
        (
            "int kind=arms[trial]-'0';",
            """ns before_bind=clock_ns(CLOCK_MONOTONIC);
        team.place(arms[trial]-'A');
        ns after_bind=clock_ns(CLOCK_MONOTONIC);
        int kind=reference?0:2;""",
        ),
        (
            "print(enter); print(exit);",
            "print(enter); print(exit); print(before_bind); print(after_bind);",
        ),
    ]:
        src = inject(src, old, new)
    if lifecycle:
        src = inject(src, "phase<=3", "phase<=4")
        anchor = 'check(feof(f) && !ferror(f) && fclose(f)==0,"schedule end");'
        src = inject(
            src,
            anchor,
            anchor
            + """
    check(omp_pause_resource_all(omp_pause_hard)==0,"team shutdown");
    check(puts("Q 1")>=0 && fflush(stdout)==0,"shutdown receipt");""",
        )
    return src.encode()


def parse(raw, stage):
    need(
        type(raw) is bytes
        and 0 < len(raw) < 2**21
        and raw.endswith(b"\n")
        and b"\r" not in raw,
        "partial log",
    )
    it = iter(raw.decode("ascii").splitlines())

    def line(prefix):
        s = next(it, "")
        need(s.startswith(prefix + " ") and len(s) < 2048, "truncated or crossed block")
        values = list(map(int, s.split()[1:]))
        need(s == prefix + " " + " ".join(map(str, values)), "noncanonical telemetry")
        return values

    owner = None
    last = 0
    thread_time = [0, 0]
    result = []
    for seed, n, phase, count, seq in plan(stage):
        kind = 2 if phase else 0
        for trial, arm in enumerate(seq):
            header = line("G")
            need(len(header) == 15, "wrong receipt")
            h = header[:13]
            before, after = header[13:]
            pair = PAIRS[ord(arm) - 65]
            need(
                h[:5] == [seed, n, phase, trial, kind]
                and 0 < h[5] != h[6] > 0
                and tuple(h[7:9]) == pair
                and h[9] == (6 * n + 4) * 8 * 512 * 4
                and h[10] == seed * 1000 + phase * 100 + trial + 1
                and last < before < after < h[11] < h[12],
                "different trial",
            )
            if owner is None:
                owner = h[5:7]
            need(owner == h[5:7], "changed team")
            last = h[-1]
            data = trace.check_graph(h, [line("R") for _ in range(16)]) if phase else []
            valid = []
            for i, worker in enumerate(data):
                stamps = [s for op in worker for s in op["samples"]]
                need(thread_time[i] <= stamps[0][1], "rolled back CPU time")
                thread_time[i] = stamps[-1][1]
                valid.append(trace.clock_valid(stamps))
            result.append(
                {
                    "seed": seed,
                    "width": n,
                    "kind": kind,
                    "experts": count,
                    "trial": trial,
                    "ticket": h[10],
                    "bind_ns": after - before,
                    "cores": list(pair),
                    "wall": h[12] - h[11],
                    "data": data,
                    "feasible": valid,
                }
            )
    if stage in ("lifecycle", "run"):
        need(line("Q") == [1], "missing shutdown")
    need(next(it, None) is None, "trailing input")
    return result
