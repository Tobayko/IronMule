// Independent unsigned oracle. The generated inputs are pure operations.
#include <bit>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <set>
#include <iterator>

using Pack=unsigned(*)(unsigned,unsigned);
using Read=bool(*)(unsigned,unsigned&,unsigned&);
struct Form {
    unsigned bits,code_first,low;
    Pack pack;
    Read read;
};
static_assert(std::numeric_limits<unsigned>::digits==32);
static void require(bool test) { if(!test) std::abort(); }

#include "codec.h"

int main() {
    unsigned valid=0,damaged=0,domain=0,invalid=0,zero=0;
    std::set<unsigned> shapes;
    for(const Form &format:layouts) {
        const auto mask=(1u<<format.bits)-1u;
        shapes.insert(format.bits*4+format.code_first*2+format.low);
        unsigned x=0,y=0;
        require(!format.read(0,x,y));
        ++zero;
        std::set<unsigned> unique;
        for(unsigned v=0;v<=mask;++v) {
            const unsigned expert=format.code_first?v/32:v%256;
            const unsigned decision=format.code_first?v%32:v/256;
            const unsigned high=format.low?mask-v:v;
            const unsigned word=high*(mask+1)+(mask-high);
            ++domain;
            if(expert>255 || decision>16) {
                require(!format.read(word,x,y));
                ++invalid;
                continue;
            }
            const unsigned result=format.pack(expert,decision);
            require(result==word && result>0 && result<=0x7fffffffu);
            require(std::popcount(result)==int(format.bits));
            require(unique.insert(result).second);
            x=y=0xffffffffu;
            require(format.read(result,x,y) && x==expert && y==decision);
            ++valid;
            for(unsigned bit=0;bit<32;++bit) {
                require(!format.read(result^(1u<<bit),x,y));
                ++damaged;
            }
        }
        require(unique.size()==17*256);
    }
    std::printf(
        "{\"formats\":%zu,\"programs\":%zu,\"valid\":%u,\"single_bit\":%u,"
        "\"envelope\":%u,\"rejected\":%u,\"zero\":%u}\n",
        shapes.size(),std::size(layouts),valid,damaged,domain,invalid,zero);
    return 0;
}
