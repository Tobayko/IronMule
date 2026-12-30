"""Independent typed recovery and C++20 lane projection for the J16 study."""

from pathlib import Path

from ironmule._experience_store import encode, sha

from . import dream_fragments469_build as build
from . import dream_pipeline441 as host
from . import dream_pipeline442_correction as fixture
from .dream_match import need

gen = build.gen
reference = host.reference
once = gen.once
DICTIONARY = "fbe92f93990de15cc4346714ab414fef78f80375437f6411d31edb240c6776af"


def language():
    table = [
        [gen.bounds(q), {k: gen.statement(k, q) for k in gen.dag.NAMES}]
        for q in (False, True)
    ]
    need(sha(encode(table)) == DICTIONARY, "unbound statements")
    return table


def trace(old, updated, arm, pressure):
    parent = gen.ancestor(arm)
    prior = old.decode("ascii")
    text = updated.decode("ascii")
    need(
        text.count(gen.name(arm)) == text.count(gen.MARKER) == 2,
        "bad kernel identifiers",
    )
    text = text.replace(gen.name(arm), gen.base.name(parent)).replace(
        gen.MARKER, gen.base.MARKER
    )
    bound = arm[0] in ("b", "e", "v")
    need(text.count(gen.CONTROL if bound else gen.BOUND) == 1, "incorrect residency")
    if bound:
        text = once(text, gen.CONTROL, gen.BOUND)
    old_body = gen.extract(prior)
    left, right = prior.split(old_body)
    need(text.startswith(left) and text.endswith(right), "caller or layout changed")
    body = text[len(left) : -len(right)]
    windowed = arm[0] in ("w", "v")
    if arm[0] == "b":
        need(body == old_body, "unexpected algorithm change")
        names = gen.dag.BASELINE
    else:
        (prefix, suffix), options = language()[int(windowed)]
        need(body.startswith(prefix) and body.endswith(suffix), "bad iteration domain")
        remaining = body[len(prefix) : -len(suffix)]
        result = []
        for _ in range(15):
            token = [k for k, s in options.items() if remaining.startswith(s)]
            need(len(token) == 1, "unbound access")
            result.append(token[0])
            remaining = remaining[len(options[token[0]]) :]
        need(not remaining, "extra operations")
        names = tuple(result)
    need(names == gen.order(pressure, arm), "changed schedule")
    # Verify material and readiness again without using the graph edges.
    for p in (0, 1):
        need(
            [k for k in names if k.startswith("u") and k[-1] == str(p)]
            == [f"u0{p}", f"u1{p}"],
            "fold order",
        )
        for h in (0, 1):
            ix = names.index
            need(
                ix("x") < ix(f"a{h}") < ix(f"c{h}{p}") < ix(f"u{h}{p}")
                and ix(f"r{p}") < ix(f"c{h}{p}")
                and ix(f"g{h}") < ix(f"u{h}{p}"),
                "unready operand",
            )
    spans = (
        [[2 * q + i, i] for q in range(2) for i in range(2)]
        if windowed
        else [[q, q] for q in range(4)]
    )
    values = [
        (2 * absolute + h, 2 * local + h if windowed else (2 * absolute + h) % 4)
        for absolute, local in spans
        for h in (0, 1)
    ]
    need(values == [(i, i % 4) for i in range(8)], "coefficient subscript")
    return {
        "names": list(names),
        "pairs": spans,
        "indices": [list(k) for k in values],
        "bound": 2 if bound else 1,
        "windowed": windowed,
    }


def _row(name):
    kind = "xragcu".index(name[0])
    h = int(name[1]) if kind >= 2 else 0
    p = int(name[-1]) if kind in (1, 4, 5) else 0
    return "{" + f"{kind},{h},{p}" + "}"


def project(old, arm, table):
    part = host._stage(old.decode("ascii"), gen.ancestor(arm), "lxmh1")
    rows = ",".join(map(_row, table["names"]))
    slots = ",".join(str(key) for _, key in table["indices"])
    fields = (
        "struct Trace_" + arm + " {\n"
        "    struct Step {int tag,h,p;};\n"
        "    static constexpr Step plan469[]={" + rows + "};\n"
        "    static constexpr int index469[]={" + slots + "};"
    )
    return once(part, "struct Trace_" + gen.ancestor(arm) + " {", fields)


def _template():
    template = Path(host.__file__).with_name("dream_matrix415.cpp").read_bytes()
    body = fixture.material(Path(host.__file__).with_suffix(".cpp"))
    cpp = host._frame(template, body)
    start = cpp.index(
        "                for(int g=0;g<8;++g) {",
        cpp.index("template<class T> static void consume441"),
    )
    end = cpp.index("            }\n    for(auto &row:m.channels)", start)
    replacement = """                int next469[2]{};
                for(int pair=0;pair<4;++pair) {
                    bool packed=false, opened[2]{},ready[2]{},factor[2]{},available[2][2]{};
                    float2 values[2]{};
                    int result[2][2]{};
                    for(const auto op:T::plan469) {
                        const int h=op.h,panel=op.p,g=2*pair+h;
                        const int column=panel*8+j;
                        if(op.tag==0) {require(!packed);packed=true;}
                        else if(op.tag==1) {require(!opened[panel]);opened[panel]=true;}
                        else if(op.tag==2) {require(packed && !ready[h]);ready[h]=true;}
                        else if(op.tag==3) {
                            const int supplier=T::im433_owner(lane,l/2,g);
                            require(0<=supplier && supplier<32 && !factor[h]);
                            const auto &s=m.channels[32*warp+supplier][T::index469[g]];
                            require(s.row==r && s.group==g && (s.mask&(1u<<16)));
                            values[h]=T::packed ? __half22float2(s.packed) : s.widened;
                            factor[h]=true;
                        } else if(op.tag==4) {
                            require(ready[h] && opened[panel] && !available[h][panel]);
                            result[h][panel]=product(m.q[r][g],m.y[column][g]);
                            available[h][panel]=true;
                        } else {
                            require(op.tag==5 && factor[h] && available[h][panel] && next469[panel]++==g);
                            const int supplier=T::im433_owner(lane,l/2,g);
                            auto &s=m.channels[32*warp+supplier][T::index469[g]];
                            require(!(s.mask&(1u<<column)));
                            s.mask|=1u<<column;
                            if(!g) {require(!wrote[column][r]);wrote[column][r]=true;}
                            auto &out=response[column][dest];
                            const int dot=result[h][panel];
                            const auto dm=values[h],ds=m.ds[column][g];
                            const float a=dm.x*ds.x,offset=dm.y*ds.y;
                            out.split+=a*float(dot);
                            out.split+=offset;
                            out.fused=std::fma(a,float(dot),out.fused);
                            out.fused+=offset;
                            require(std::isfinite(out.split) && std::isfinite(out.fused));
                            if(column>=live) require(out.split==0 && out.fused==0);
                        }
                    }
                }
                require(next469[0]==8 && next469[1]==8);
"""
    return cpp[:start] + replacement + cpp[end:]


def program(stock, raw):
    previous, generated = build.headers(stock, raw)
    cpp = _template()
    decode = host.earlier.host.old.decode(
        host.earlier.host.gen.planner.CONTROL,
        host.earlier.host.gen.base.planner.plan(raw),
    )
    selectors = []
    evidence = {}
    for arm in gen.ARMS:
        original = gen.ancestor(arm)
        control = gen.cpu_control(arm)
        table = trace(previous[original], generated[arm], arm, raw["before468.json"])
        part = project(previous[original], control, table)
        evidence[arm] = {
            "trace": table,
            "cpu": control,
            "cpp": sha(part.encode("ascii")),
            "compiled_header": sha(generated[arm]),
            "parent": sha(previous[original]),
        }
        if control == arm:
            decode += part
            selectors.append(
                f'    if(!std::strcmp(argv[1],"{arm}")) dispatch=project441<Trace_{arm}>;'
            )
        else:
            need(
                evidence[arm]["cpp"] == evidence[control]["cpp"]
                and table["bound"] != evidence[control]["trace"]["bound"],
                "invalid reuse",
            )
    need(len(selectors) == 12, "missing CPU trace")
    return (
        once(cpp, "    // IM441_SELECT", "\n".join(selectors)).encode("ascii"),
        decode.encode("ascii"),
        evidence,
    )
