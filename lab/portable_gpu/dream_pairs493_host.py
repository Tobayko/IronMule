"""Extend the pinned host verifier for the exact SM86 paired study.

The original verifier is not changed. Only two new, bounded page shapes
are added. Input words remain data, never native executable text.
"""

from pathlib import Path

from ironmule._experience_store import sha

from . import dream_pairs493_ir as ir
from .dream_match import need

BASE = "bafb63d62c9eb32d3bd4ffc7ff5f272bb4992ce548dfe2064a1c4a59735d7495"
DRIVER = "c17057c7e1c9cd7fe7ce5afd7340ada109c9a4f5ca58146f8030e02a4941074e"


def change(raw, start, end, n=1):
    need(raw.count(start) == n and start != end, "unexpected host scope " + start[:30])
    return raw.replace(start, end)


def between(raw, head, tail, replacement):
    need(raw.count(head) == raw.count(tail) == 1, "unknown host body")
    a, b = raw.index(head), raw.index(tail)
    need(a < b, "inverted boundary")
    return raw[:a] + replacement + raw[b:]


def common(raw, state):
    """Check all descriptor fields, both weight planes and issued operands."""
    raw = change(raw, "static int sample=", state + "\nstatic int sample=")
    raw = change(raw, "original_y[16][8][36]", "original_y[16][16][36]")
    raw = change(
        raw, "span=width*72+128*pitch;", "span=width*72+(width==16?64:128)*pitch;"
    )
    raw = change(raw, "addr<=p+8", "addr<=p+12")
    raw = change(
        raw,
        "return field==0 ? expert : field==1 ? low : low+active;",
        """check((expected_mask>>field)&1u,"unexpected-field");
            return field==0 ? U(expert) : field==1 ? U(descriptor_start) :
                   field==2 ? U(descriptor_end) : private_word;""",
    )
    raw = change(raw, "row>=0 && row<128", "row>=0 && row<(width==16 ? 64 : 128)")
    raw = change(raw, "const int i=64*cta+8*", "const int i=64*cta+row_bias+8*")
    raw = between(
        raw,
        "            const int plane=local/(36*width);",
        "            if(valid) src=packed",
        r"""            const int panel=local/576;
            const int plane=(local%576)/288;
            const int vector=((local%576)%288)/4;
            const int col=panel*8+vector/9;
            const bool valid=col<active;
            bit=4+panel;
            check(t==72*plane+vector && bool(dead)!=valid,"zero-fill");
            const int slab=2*it+plane;
            check(addr==root[2]+144*(slab*columns+low)+
                  (valid ? 16*(72*panel+vector) : 0),"plane-address");
""",
    )
    raw = change(raw, "copies==1024+18*width", "copies==(width==16?512:1024)+18*width")
    raw = change(
        raw,
        "(t<144 ? (width==8 ? 31 : 63) : 15)",
        "((width==16 ? 3 : 15) | (t<144 ? (width==16 ? 48 : 16) : 0))",
    )
    raw = change(raw, "4096+72*width", "(width==16 ? 2048 : 4096)+72*width", 4)
    raw = change(raw, "4096+width*72", "(width==16 ? 2048 : 4096)+width*72")
    raw = change(
        raw, "const int row=j%512-64*cta;", "const int row=j%512-64*cta-row_bias;"
    )
    raw = change(
        raw,
        "row<64 && !written[col][row]",
        "row<(width==16?32:64) && !written[col][row]",
    )
    raw = change(raw, "response[col][", "response[start_column+col][", 2)
    return raw


def reader(raw):
    raw = change(
        raw, "Matrix,Shuffle,Dot\n", "Matrix,Shuffle,Dot," + ",".join(ir.EXTRA) + "\n"
    )
    raw = change(
        raw,
        "struct Trace { U visits,lanes,warps; };",
        "struct Trace { U visits,lanes,warps,issued; };",
    )
    raw = change(raw, "sizeof(Trace)==12", "sizeof(Trace)==16")
    raw = between(
        raw,
        '    check(!std::memcmp(m.magic,"IM64",4)',
        "    take(f,constants,",
        r"""    check(!std::memcmp(m.magic,"IM93",4) && m.abi==2 && m.phase<=2 &&
          m.width==(m.phase==2 ? 16u : 8u) && m.pitch==32 && m.mask==7 &&
          m.slots==1 && m.capacity==4680 && m.capacity<=limit &&
          m.count==(m.phase==2 ? 1084u : m.phase==1 ? 1103u : 1072u) &&
          m.count<=1200 && m.regs==first_constant &&
          m.literals>0 && m.literals<256,"layout");
    used_page=m.phase;
    layout.phase=0;
""",
    )
    raw = change(raw, "z.op<=Dot", "z.op<=Panel")
    raw = change(
        raw,
        "if(z.op==Jump || z.op==Escape || z.op==Mark)",
        "if(z.op==Jump || z.op==Escape || z.op==Mark || z.op==JumpWhen)",
    )
    raw = change(
        raw,
        "        if(z.op==Escape) {",
        r"""        if(z.op>=UgtOr) {
            check(used_page && i<41+400,"extra-instruction-location");
            if(z.op==JumpWhen) check(flag(z.a[0]) && z.arity==1 && z.imm>i,"conjunction");
            if(z.op==Strong) check(z.arity==2 && z.a[0]<256 && z.a[1]==2 && !z.imm,"volatile");
            if(z.op==LopBoth) check(z.arity==5 && z.a[0]<256 && z.a[4]>=320 &&
                  z.a[4]<pt && z.imm==0xc0,"logical-pair");
            if(z.op==UgtOr || z.op==Equal) check(z.arity==4 && z.a[0]>=320 &&
                  z.a[0]<pt && flag(z.a[3]),"comparison");
            if(z.op==Panel) check(z.arity==2 && used_page==2 && !z.imm && !z.aux,"full-plane");
        }
        if(z.op==Escape) {""",
    )
    raw = change(
        raw,
        '    check(escape>0 && loop_entry>0,"loop");',
        r"""    check(escape>0 && loop_entry>0,"loop");
    if(used_page) check(program[used_page==1 ? 41 : 1083].op==Halt,
                        "missing-page-sentinel");""",
    )
    raw = change(
        raw,
        "return mode==1 ? low+t+0x200000 : mode==2 ? (low+t+37)%columns : id(t);",
        """check(mode==3 && t>=0 && t<active,"label");
        return int(label[t]);""",
    )
    raw = change(
        raw,
        "const int row=16*(t/32)+8*((t/2)%2)+((t/4)%8);",
        "const int row=16*((t/32)%(width==16 ? 4 : 8))+8*((t/2)%2)+((t/4)%8);",
    )
    raw = change(raw, "4096+72*width", "(width==16 ? 2048 : 4096)+72*width")
    raw = change(raw, "4096+width*72", "(width==16 ? 2048 : 4096)+width*72")
    raw = change(
        raw,
        "case Global: {\n                const bool ids=desc[t]==7;",
        """case Strong: case Global: {
                const bool ids=desc[t]==int(expected_mask);
                if(op==Strong) check(!ids && expected_mask==15,"speculation");""",
    )
    raw = change(
        raw,
        "case Copy: case Fill:\n                issue(t,Q(read(0))+z.imm,pair(r[1],t)+z.aux,16,op==Fill,op==Fill && !pred(2));",
        """case Copy: case Fill: case Panel:
                issue(t,Q(read(0))+z.imm,pair(r[1],t)+z.aux,16,op!=Copy,op==Fill && !pred(2));""",
    )
    raw = change(
        raw,
        "case NeAnd: d=",
        r"""case Equal: d=read(1)==read(2) && pred(3);break;
            case UgtOr: d=read(1)>read(2) || pred(3);break;
            case LopBoth: {
                const U v=table(read(1),read(2),read(3),z.imm);
                d=v;
                regs[r[4]][t]=U(v!=0);
                break;
            }
            case NeAnd: d=""",
    )
    raw = change(
        raw,
        "            ++trace.visits;",
        r"""            ++trace.visits;
            U executing=0;
            for(int t=0;t<threads;++t) if(pc[t]==current) executing|=1U<<(t/32);
            trace.issued+=std::popcount(executing);
            if(used_page && current==40) {
                for(int t=0;t<threads;++t)
                    check(pc[t]==40 && get(92,t)==code493 && get(7,t)==U(expert),"wrong-route");
            }""",
    )
    raw = change(
        raw,
        "bool take=enabled(z.pred,t);",
        "bool take=enabled(z.pred,t);\n                if(op==JumpWhen) take=take && enabled(z.a[0],t);",
    )
    raw = change(raw, "case Escape:case Jump:", "case Escape:case Jump:case JumpWhen:")
    raw = change(raw, "v==(active ? 7 : 6)", "v==int(expected_mask)")
    raw = change(
        raw,
        'for(bool v:written[j]) check(v,"missing-output");',
        'for(int i=0;i<64;++i) check(written[j][i]==(width==8 || i<32),"missing-output");',
    )
    raw = change(
        raw,
        "tile_count==8*(4+width/2) && dot_count==8*width",
        "tile_count==64 && dot_count==64",
    )
    raw = change(raw, "stores==active*64", "stores==active*(width==16?32:64)")
    return raw


def sources():
    stock = ir.prior.body.sources()
    driver = Path(__file__).with_name("dream_pairs493.cpp").read_bytes()
    need(
        sha(driver) == DRIVER
        and sha(stock["main.cpp"]) == BASE
        and sha(stock["ptx.hpp"]) == ir.prior.body.PTX,
        "changed host inputs",
    )
    state, loop = driver.decode("ascii").split("// --- launch ---")
    body = stock["main.cpp"].decode("ascii").split("static void corpus(", 1)[0]
    header = common(stock["ptx.hpp"].decode("ascii"), state)
    return {
        "main.cpp": (reader(body) + loop).encode("ascii"),
        "ptx.hpp": header.encode("ascii"),
    }
