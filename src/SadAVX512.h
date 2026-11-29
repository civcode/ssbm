#pragma once
#include <immintrin.h>
#include <cstdint>
#include <cstring>
#include <algorithm>

namespace mycv { namespace detail {
// Each 128-bit lane contributes 8 consecutive disparities to a and the
// following 8 to b. The register's byte width is the number of disparities.
template<int Width> struct SadVec;
#define SSBM_SAD_VEC(W, T, P, LOAD) \
template<> struct SadVec<W> { \
    using V = T; \
    static V zero() { return P##_setzero_si##W(); } \
    static V load(const unsigned char* p) { return LOAD; } \
    static V broadcast4(std::uint32_t x) { return P##_set1_epi32(static_cast<int>(x)); } \
    static V broadcast1(unsigned char x) { return P##_set1_epi8(static_cast<char>(x)); } \
    static V sad(V f,V r) { return P##_dbsad_epu8(f,r,0x94); } \
    static V add(V a,V b) { return P##_add_epi16(a,b); } \
    static V sub(V a,V b) { return P##_sub_epi16(a,b); } \
    static V diff(V a,V b) { return P##_sub_epi8(P##_max_epu8(a,b),P##_min_epu8(a,b)); } \
    static V low(V a,V z) { return P##_unpacklo_epi8(a,z); } \
    static V high(V a,V z) { return P##_unpackhi_epi8(a,z); } \
};
// The macro uses the register bit width, not the number of disparities.
SSBM_SAD_VEC(128, __m128i, _mm, _mm_loadu_si128(reinterpret_cast<const __m128i*>(p)))
SSBM_SAD_VEC(256, __m256i, _mm256, _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p)))
SSBM_SAD_VEC(512, __m512i, _mm512, _mm512_loadu_si512(p))
#undef SSBM_SAD_VEC

inline void sadStore16(unsigned* dst, __m256i words, bool add)
{
    __m512i v = _mm512_cvtepu16_epi32(words);
    if (add) v = _mm512_add_epi32(v,_mm512_loadu_si512(dst));
    _mm512_storeu_si512(dst,v);
}
template<int Bits> inline void sadFlush(unsigned* dst, typename SadVec<Bits>::V a,
                                         typename SadVec<Bits>::V b, bool add)
{
    if constexpr (Bits == 128) {
        sadStore16(dst,_mm256_inserti128_si256(_mm256_castsi128_si256(a),b,1),add);
    } else if constexpr (Bits == 256) {
        sadStore16(dst,_mm256_permute2x128_si256(a,b,0x20),add);
        sadStore16(dst+16,_mm256_permute2x128_si256(a,b,0x31),add);
    } else {
        const __m512i i0 = _mm512_setr_epi64(0,1,8,9,2,3,10,11);
        const __m512i i1 = _mm512_setr_epi64(4,5,12,13,6,7,14,15);
        const __m512i p0 = _mm512_permutex2var_epi64(a,i0,b);
        const __m512i p1 = _mm512_permutex2var_epi64(a,i1,b);
        sadStore16(dst,_mm512_castsi512_si256(p0),add);
        sadStore16(dst+16,_mm512_extracti64x4_epi64(p0,1),add);
        sadStore16(dst+32,_mm512_castsi512_si256(p1),add);
        sadStore16(dst+48,_mm512_extracti64x4_epi64(p1,1),add);
    }
}

// Interior only: caller guarantees 5 readable bytes beyond the last
// logical reference pixel for windows >=5. Feature reads are always within
// the window. Small windows use only exact-width loads.
// Rem=3 uses an overlapping 4-byte group and subtracts the duplicate.
// Chunk bound is based on true ws pixels; modular intermediate additions
// are valid because the corrected sum is <=65535 at each row boundary.
template<int Bits, int Rem, bool Small=false, int FixedWS=0, bool SingleChunk=false>
inline void sadTile512(const unsigned char* feat, std::size_t fs,
                       const unsigned char* ref, std::size_t rs,
                       int ws, unsigned* dst)
{
    if constexpr (FixedWS) ws=FixedWS;
    using S = SadVec<Bits>;
    using V = typename S::V;
    const V z = S::zero();
    const int main = ws & ~3;
    const int chunk = SingleChunk ? ws : 65535 / (ws * 255);
    for (int mb=0; mb<ws; mb+=chunk) {
        const int me = std::min(ws,mb+chunk);
        V a=z,b=z;
        for (int m=mb; m<me; ++m) {
            const auto* f=feat+std::size_t(m)*fs;
            const auto* r=ref+std::size_t(m)*rs;
            if constexpr (Small) {
                for (int n=0;n<ws;++n) {
                    const V diff=S::diff(S::load(r+n),S::broadcast1(f[n]));
                    a=S::add(a,S::low(diff,z)); b=S::add(b,S::high(diff,z));
                }
            } else {
                for (int n=0;n<main;n+=4) {
                    std::uint32_t f4; std::memcpy(&f4,f+n,4);
                    const V v=S::broadcast4(f4);
                    a=S::add(a,S::sad(v,S::load(r+n)));
                    b=S::add(b,S::sad(v,S::load(r+n+8)));
                }
                const int n=Rem==3?main-1:main;
                if constexpr (Rem==3) {
                    std::uint32_t f4; std::memcpy(&f4,f+n,4);
                    const V v=S::broadcast4(f4);
                    a=S::add(a,S::sad(v,S::load(r+n)));
                    b=S::add(b,S::sad(v,S::load(r+n+8)));
                }
                const V diff=S::diff(S::load(r+n),S::broadcast1(f[n]));
                if constexpr (Rem==3) {
                    a=S::sub(a,S::low(diff,z)); b=S::sub(b,S::high(diff,z));
                } else {
                    a=S::add(a,S::low(diff,z)); b=S::add(b,S::high(diff,z));
                }
            }
        }
        sadFlush<Bits>(dst,a,b,mb!=0);
    }
}
template<int Bits> inline void sadTile512(const unsigned char* f,std::size_t fs,
                                          const unsigned char* r,std::size_t rs,
                                          int ws,unsigned* dst)
{
    if (ws<=3) sadTile512<Bits,1,true>(f,fs,r,rs,ws,dst);
    else if (ws%4==3) sadTile512<Bits,3>(f,fs,r,rs,ws,dst);
    else sadTile512<Bits,1>(f,fs,r,rs,ws,dst);
}
} }
