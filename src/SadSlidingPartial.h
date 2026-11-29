#pragma once
#include <immintrin.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstring>

namespace mycv { namespace detail { namespace {
// A single sliding-SAD vector gives eight consecutive candidates. A four-byte
// feature group needs exactly count+3 reference bytes, not a full XMM load.
// Masked AVX512VL loads or an exact 11-byte AVX2 load make edge cases safe.
#if defined(__AVX2__)
struct PartialMpsad {
    template<bool Padded> static __m128i group(const unsigned char* r, int) {
        if constexpr(Padded) return _mm_loadu_si128(reinterpret_cast<const __m128i*>(r));
        // Bytes 0..7 and 7..10 overlap at byte 7; both loads are in bounds.
        std::uint32_t last; std::memcpy(&last,r+7,4);
        return _mm_or_si128(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(r)),
                            _mm_slli_si128(_mm_cvtsi32_si128(static_cast<int>(last)),7));
    }
    static __m128i bytes(const unsigned char* r,int) {
        return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(r));
    }
    static __m128i sad(__m128i f,__m128i r) { return _mm_mpsadbw_epu8(r,f,0); }
    static void store(unsigned* out,__m256i v,int) {
        _mm256_storeu_si256(reinterpret_cast<__m256i*>(out),v);
    }
};
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
struct PartialDbsad {
    template<bool Padded> static __m128i group(const unsigned char* r,int count) {
        if constexpr(Padded) return _mm_loadu_si128(reinterpret_cast<const __m128i*>(r));
        else return _mm_maskz_loadu_epi8(static_cast<__mmask16>((1u<<(count+3))-1),r);
    }
    static __m128i bytes(const unsigned char* r,int count) {
        return _mm_maskz_loadu_epi8(static_cast<__mmask16>((1u<<count)-1),r);
    }
    static __m128i sad(__m128i f,__m128i r) { return _mm_dbsad_epu8(f,r,0x94); }
    static void store(unsigned* out,__m256i v,int count) {
        _mm256_mask_storeu_epi32(out,static_cast<__mmask8>((1u<<count)-1),v);
    }
};
#endif
#if defined(__AVX2__)
template<class Ops,int Rem,bool Small,bool Padded,int FixedCount=0>
inline void sadSlidingGroup(const unsigned char* feat,std::size_t fs,
                            const unsigned char* ref,std::size_t rs,
                            int ws,int count,unsigned* out)
{
    if constexpr(FixedCount) count=FixedCount;
    const __m128i z=_mm_setzero_si128();
    const int chunk=65535/(ws*255), main=ws&~3;
    __m256i total=_mm256_setzero_si256();
    for(int mb=0;mb<ws;mb+=chunk) {
        __m128i acc=z;
        for(int y=mb;y<std::min(ws,mb+chunk);++y) {
            const auto* f=feat+std::size_t(y)*fs;
            const auto* r=ref+std::size_t(y)*rs;
            if constexpr(!Small) {
                for(int x=0;x<main;x+=4) {
                    std::uint32_t f4; std::memcpy(&f4,f+x,4);
                    acc=_mm_add_epi16(acc,Ops::sad(_mm_set1_epi32(static_cast<int>(f4)),Ops::template group<Padded>(r+x,count)));
                }
                if constexpr(Rem==3) {
                    const int x=main-1;
                    std::uint32_t f4; std::memcpy(&f4,f+x,4);
                    acc=_mm_add_epi16(acc,Ops::sad(_mm_set1_epi32(static_cast<int>(f4)),Ops::template group<Padded>(r+x,count)));
                }
            }
            const int begin=Small?0:Rem==3?main-1:main;
            const int end=Small?ws:begin+1;
            for(int x=begin;x<end;++x) {
                const __m128i v=_mm_set1_epi8(static_cast<char>(f[x]));
                const __m128i b=Ops::bytes(r+x,count);
                const __m128i diff=_mm_unpacklo_epi8(_mm_sub_epi8(_mm_max_epu8(v,b),_mm_min_epu8(v,b)),z);
                if constexpr(!Small && Rem==3) acc=_mm_sub_epi16(acc,diff);
                else acc=_mm_add_epi16(acc,diff);
            }
        }
        total=_mm256_add_epi32(total,_mm256_cvtepu16_epi32(acc));
    }
    Ops::store(out,total,count);
}
template<class Ops,bool Padded,int FixedCount=0>
inline void sadSlidingGroup(const unsigned char* f,std::size_t fs,
                            const unsigned char* r,std::size_t rs,
                            int ws,int count,unsigned* out)
{
    if(ws<=3) sadSlidingGroup<Ops,1,true,Padded,FixedCount>(f,fs,r,rs,ws,count,out);
    else if(ws%4==3) sadSlidingGroup<Ops,3,false,Padded,FixedCount>(f,fs,r,rs,ws,count,out);
    else sadSlidingGroup<Ops,1,false,Padded,FixedCount>(f,fs,r,rs,ws,count,out);
}
#endif
#if defined(__AVX2__)
inline void sadSliding8Avx2(const unsigned char* f,std::size_t fs,
                           const unsigned char* r,std::size_t rs,
                           int ws,int spare,unsigned* out)
{
    if(spare>=5) sadSlidingGroup<PartialMpsad,true,8>(f,fs,r,rs,ws,8,out);
    else sadSlidingGroup<PartialMpsad,false,8>(f,fs,r,rs,ws,8,out);
}
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
inline void sadSlidingPartial512(const unsigned char* f,std::size_t fs,
                               const unsigned char* r,std::size_t rs,
                               int ws,int count,int spare,unsigned* out)
{
    if(count>=8) {
        if(spare+count-8>=5) sadSlidingGroup<PartialDbsad,true,8>(f,fs,r,rs,ws,8,out);
        else sadSlidingGroup<PartialDbsad,false,8>(f,fs,r,rs,ws,8,out);
        count-=8; r+=8; out+=8;
    }
    if(count) sadSlidingGroup<PartialDbsad,false>(f,fs,r,rs,ws,count,out);
}
#endif
} } }
