"""Lower request-local common subexpressions to AVX-512 Q8_0 arithmetic.

The four-block profile supplies the eligible operator depth. Traversal
orders follow a separate destructive-write analysis. Source text cannot be
supplied as a proposal. All emitted code is for the isolated laboratory.
"""

from dataclasses import asdict, dataclass
from itertools import product

from ironmule._experience_store import encode, sha
from ironmule.row_rewrite import Schedule, synthesize

from . import dream_dense_ir as dense
from . import dream_joint_cpu as joint
from .dream_match import need

inject = joint.inject
PARENT = dense.Program(2, 6, True, False, True)


@dataclass(frozen=True)
class Plan:
    bucket: bool
    schedule: Schedule
    preload: bool

    def __post_init__(self):
        need(
            type(self.bucket) is type(self.preload) is bool
            and type(self.schedule) is Schedule
            and self.schedule.admissible
            and self.schedule.reverse == self.schedule.compact,
            "unsupported expansion",
        )

    @property
    def name(self):
        return "eq_" + sha(encode(asdict(self)))[:16]

    @property
    def program(self):
        return dense.Program(2, 6, True, False, self.preload)


def search():
    orders, evidence = synthesize()
    plans = tuple(Plan(*v) for v in product((False, True), orders, (True, False)))
    need(len({p.name for p in plans}) == len(plans) == 8, "incomplete factorial")
    return plans, evidence


def propose(profile, expected, isa):
    need(
        sha(encode(profile) + b"\n") == expected
        and profile["adopt"] is False
        and profile["g2"] is False
        and profile["training_labels"] == 0
        and profile["accuracy"] == "four_block_logits_tokens_events",
        "unbound survey",
    )
    if not dense.REQUIRES <= set(isa):
        return {"action": "pause", "reason": "cpu_isa", "adopt": False}
    cases = profile["cases"]
    need(len(cases) == 12 and [x["case"] for x in cases] == list(range(12)), "scope")
    # Recover only a replicated opportunity across all three natural
    # 55-pairs and the three larger mixtures. No evidence from a forced
    # all-duplicate fixture can cause a launch.
    targets = [0, 1, 2, 8, 9, 10]
    scores = []
    for layer in range(4):
        limits = [
            min(row["layers"][layer]["tile_scenario_ns"] for row in cases[i]["samples"])
            for i in targets
        ]
        scores.append(min(limits))
    if max(scores) <= 0:
        return {"action": "pause", "reason": "no_repeated_work", "adopt": False}
    layers = [i for i, n in enumerate(scores) if n == max(scores)]
    if layers != [0]:
        return {"action": "pause", "reason": "requires_new_dispatch", "adopt": False}
    plans, checks = search()
    return {
        "action": "isolate_first_projection",
        "lowest_modelled_ns": scores,
        "max_layers": 1,
        "survey": expected,
        "search": checks,
        "programs": [asdict(p) for p in plans],
        "tile": 6,
        "distinct_units": True,
        "no_equal_bytes": "preserve_arithmetic",
        "cross_request": False,
        "adopt": False,
        "g2": False,
        "origin": "common_subexpression_elimination_and_in_place_reconstruction",
        "control": asdict(PARENT),
    }


def lookup(p):
    """Emit either a direct comparison or an indexed candidate chain."""
    need(type(p) is Plan, "untrusted lowering")
    declaration = setup = insert = ""
    if p.bucket:
        declaration = "int links[MAX_N];"
        setup = "int head[256]={};"
        loop = """const auto slot=static_cast<uint8_t>(b[i*K].qs[0]);
            for(int j=head[slot]-1;j>=0;j=links[j]){"""
        insert = """links[r]=head[slot]-1; head[slot]=r+1;"""
    else:
        loop = "for(int j=base;j<plan.count;++j){"
    where = "start+(r-base)" if p.schedule.compact else "i"
    # local rank is monotone. Keep scratch positions inside the caller's
    # original request even when two requests share a fused multiply.
    return f"""
static inline void {p.name}_classify(const block_q8_0 *b,int n,int groups,Layout &plan){{
    const int size=n/groups;
    {declaration}
    for(int start=0;start<n;start+=size){{
        [[maybe_unused]] const int base=plan.count;
        {setup}
        for(int i=start;i<start+size;++i){{
            int r=-1;
            {loop}
                ++plan.compares;
                if(std::memcmp(b+plan.rows[j]*K,b+i*K,K*sizeof(block_q8_0))==0){{
                    r=j; break;
                }}
            }}
            if(r<0){{
                r=plan.count++;
                plan.rows[r]=i;
                plan.dst[r]={where};
                {insert}
            }}
            plan.restore[i]=plan.dst[r];
            plan.first[i]=plan.rows[r];
            GGML_ASSERT(plan.restore[i]>=start && plan.restore[i]<=i);
        }}
    }}
}}
"""


def emit(p):
    need(type(p) is Plan, "bad program")
    program = p.program
    x = dense.emit(program).replace(program.name, p.name)
    x = inject(x, "int base,int j,int n){", "int base,int j,int n,const Layout &plan){")
    for j in range(program.columns):
        needle = f"c+(j+{j})*M"
        need(x.count(needle) == program.pairs, "unexpected store fanout")
        x = x.replace(needle, f"c+plan.dst[j+{j}]*M")
    x = inject(
        x,
        "int n,int t,Times &cost){",
        "int t,Times &cost,const Layout &plan){\nconst int n=plan.count;",
    )
    x = inject(
        x, "input[(j+col<n?j+col:n-1)*K+l]", "input[plan.rows[j+col<n?j+col:n-1]*K+l]"
    )
    x = inject(x, "_tile(x,y,out,i,j,n);", "_tile(x,y,out,i,j,n,plan);")
    loop = "int i=total-1;i>=0;--i" if p.schedule.reverse else "int i=0;i<total;++i"
    extra = f"""
static NOINLINE void {p.name}_go(const block_q8_0 *a,const block_q8_0 *b,float *c,
                       int total,int groups,int t,Times &cost,Layout &info,bool shadow){{
    {p.name}_classify(b,total,groups,info);
    GGML_ASSERT(info.count>=groups && info.count<=total);
    if(shadow || ((info.count+5)/6)==((total+5)/6)){{
        info.path=shadow?3:2;
        programs[2](a,b,c,total,t,cost);
        return;
    }}
    info.path=1;
    {p.name}(a,b,c,t,cost,info);
    info.expand=mono();
    for({loop}){{
        const int from=info.restore[i];
        if(i==from) continue;
        // Producers and readers own exactly the same 4096 channels.
        std::memcpy(c+i*M+t*(M/2),c+from*M+t*(M/2),(M/2)*sizeof(float));
        ++info.copies;
    }}
}}
"""
    return lookup(p) + x + "\n" + extra
