#pragma once
#include "SadWide512.h"

namespace mycv { namespace detail { namespace {
// Compile-time window and row-chunk limits for representative odd windows.
// Keep the generic implementation for every other supported size.
template<int Bits> inline void sadFixed512(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,unsigned* out)
{
    switch(ws) {
    case 15: sadTile512<Bits,3,false,15>(f,fs,r,rs,ws,out); break;
    case 17: sadTile512<Bits,1,false,17>(f,fs,r,rs,ws,out); break;
    case 21: sadTile512<Bits,1,false,21>(f,fs,r,rs,ws,out); break;
    case 31: sadTile512<Bits,3,false,31>(f,fs,r,rs,ws,out); break;
    default: sadTile512<Bits>(f,fs,r,rs,ws,out); break;
    }
}
inline void sadFixed128x2(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,unsigned* out)
{
    switch(ws) {
    case 15: sadTile128x2<3,false,15>(f,fs,r,rs,ws,out); break;
    case 17: sadTile128x2<1,false,17>(f,fs,r,rs,ws,out); break;
    case 21: sadTile128x2<1,false,21>(f,fs,r,rs,ws,out); break;
    case 31: sadTile128x2<3,false,31>(f,fs,r,rs,ws,out); break;
    default: sadTile128x2(f,fs,r,rs,ws,out); break;
    }
}
} } }
