#pragma once
#include "SadAVX512.h"

namespace mycv { namespace detail { namespace {
// Two 64-candidate ZMM tiles in lockstep: four accumulators share each
// feature broadcast. Same 5-byte reference-margin contract as sadTile512.
template<int Rem,bool Small=false,int FixedWS=0,bool SingleChunk=false>
inline void sadTile128x2(const unsigned char* feat,std::size_t fs,
                         const unsigned char* ref,std::size_t rs,
                         int ws,unsigned* dst)
{
    if constexpr(FixedWS) ws=FixedWS;
    using S=SadVec<512>;
    const auto z=S::zero();
    const int main=ws&~3,chunk=SingleChunk?ws:65535/(ws*255);
    for(int mb=0;mb<ws;mb+=chunk) {
        __m512i a0=z,b0=z,a1=z,b1=z;
        for(int y=mb;y<std::min(ws,mb+chunk);++y) {
            const auto* f=feat+std::size_t(y)*fs;
            const auto* r=ref+std::size_t(y)*rs;
            auto group=[&](int x) {
                std::uint32_t f4; std::memcpy(&f4,f+x,4);
                const auto v=S::broadcast4(f4);
                a0=S::add(a0,S::sad(v,S::load(r+x)));
                b0=S::add(b0,S::sad(v,S::load(r+x+8)));
                a1=S::add(a1,S::sad(v,S::load(r+x+64)));
                b1=S::add(b1,S::sad(v,S::load(r+x+72)));
            };
            if constexpr(!Small) {
                for(int x=0;x<main;x+=4) group(x);
                if constexpr(Rem==3) group(main-1);
            }
            const int begin=Small?0:Rem==3?main-1:main;
            const int end=Small?ws:begin+1;
            for(int x=begin;x<end;++x) {
                const auto v=S::broadcast1(f[x]);
                const auto d0=S::diff(S::load(r+x),v),d1=S::diff(S::load(r+x+64),v);
                if constexpr(!Small && Rem==3) {
                    a0=S::sub(a0,S::low(d0,z)); b0=S::sub(b0,S::high(d0,z));
                    a1=S::sub(a1,S::low(d1,z)); b1=S::sub(b1,S::high(d1,z));
                } else {
                    a0=S::add(a0,S::low(d0,z)); b0=S::add(b0,S::high(d0,z));
                    a1=S::add(a1,S::low(d1,z)); b1=S::add(b1,S::high(d1,z));
                }
            }
        }
        sadFlush<512>(dst,a0,b0,mb!=0);
        sadFlush<512>(dst+64,a1,b1,mb!=0);
    }
}
inline void sadTile128x2(const unsigned char* f,std::size_t fs,
                         const unsigned char* r,std::size_t rs,
                         int ws,unsigned* dst)
{
    if(ws<=3) sadTile128x2<1,true>(f,fs,r,rs,ws,dst);
    else if(ws%4==3) sadTile128x2<3>(f,fs,r,rs,ws,dst);
    else sadTile128x2<1>(f,fs,r,rs,ws,dst);
}
} } }
