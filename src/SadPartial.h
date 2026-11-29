#pragma once
#include <emmintrin.h>
#include <algorithm>
#include <cstring>

namespace mycv { namespace detail { namespace {
// The feature pointer describes its actual window origin, independent of
// the position of the tail within the reference search range.
// Exactly count bytes per reference column (1..15) are readable. 8 is
// common for configured multiples of 8; no load reads beyond the row.
// Internal linkage avoids cross-TU ISA coalescing.
inline void sadPartial(const unsigned char* f, size_t fs,
                       const unsigned char* r, size_t rs,
                       int ws, int count, unsigned* out)
{
    const __m128i z=_mm_setzero_si128();
    const int chunk=65535/(ws*255);
    __m128i sum0=z,sum1=z,sum2=z,sum3=z;
    for(int mb=0;mb<ws;mb+=chunk) {
        __m128i lo=z,hi=z;
        for(int y=mb;y<std::min(ws,mb+chunk);++y) {
            const auto* fp=f+size_t(y)*fs;
            const auto* rp=r+size_t(y)*rs;
            for(int x=0;x<ws;++x) {
                __m128i ref;
                if(count==8) ref=_mm_loadl_epi64(reinterpret_cast<const __m128i*>(rp+x));
                else {
                    alignas(16) unsigned char bytes[16]={};
                    std::memcpy(bytes,rp+x,static_cast<size_t>(count));
                    ref=_mm_load_si128(reinterpret_cast<const __m128i*>(bytes));
                }
                const __m128i v=_mm_set1_epi8(static_cast<char>(fp[x]));
                const __m128i diff=_mm_adds_epu8(_mm_subs_epu8(ref,v),_mm_subs_epu8(v,ref));
                lo=_mm_add_epi16(lo,_mm_unpacklo_epi8(diff,z));
                hi=_mm_add_epi16(hi,_mm_unpackhi_epi8(diff,z));
            }
        }
        sum0=_mm_add_epi32(sum0,_mm_unpacklo_epi16(lo,z));
        sum1=_mm_add_epi32(sum1,_mm_unpackhi_epi16(lo,z));
        sum2=_mm_add_epi32(sum2,_mm_unpacklo_epi16(hi,z));
        sum3=_mm_add_epi32(sum3,_mm_unpackhi_epi16(hi,z));
    }
    alignas(16) unsigned sums[16];
    _mm_store_si128(reinterpret_cast<__m128i*>(sums),sum0);
    _mm_store_si128(reinterpret_cast<__m128i*>(sums+4),sum1);
    _mm_store_si128(reinterpret_cast<__m128i*>(sums+8),sum2);
    _mm_store_si128(reinterpret_cast<__m128i*>(sums+12),sum3);
    std::memcpy(out,sums,size_t(count)*sizeof(*out));
}
} } }
