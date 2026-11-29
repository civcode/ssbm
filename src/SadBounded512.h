#pragma once
#include "SadWide512.h"

namespace mycv { namespace detail { namespace {
// Trusted 0..62 inputs, odd ws <=31. 31*31*62=59582 <65536.
// The duplicate pixel in Rem=3 is subtracted with modular arithmetic,
// leaving the exact bounded total at the end of each row.
// Existing five-byte logical margin must still be guaranteed.
static_assert(31*31*62<=65535);
template<int Bits> inline void sadBounded512(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,unsigned* out)
{
    if(ws<=3) sadTile512<Bits,1,true,0,true>(f,fs,r,rs,ws,out);
    else if(ws%4==3) sadTile512<Bits,3,false,0,true>(f,fs,r,rs,ws,out);
    else sadTile512<Bits,1,false,0,true>(f,fs,r,rs,ws,out);
}
inline void sadBounded128x2(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,unsigned* out)
{
    if(ws<=3) sadTile128x2<1,true,0,true>(f,fs,r,rs,ws,out);
    else if(ws%4==3) sadTile128x2<3,false,0,true>(f,fs,r,rs,ws,out);
    else sadTile128x2<1,false,0,true>(f,fs,r,rs,ws,out);
}
} } }
