#pragma once
#include <immintrin.h>
#include <cstddef>
#include <cstring>

namespace mycv { namespace detail { namespace {
// Internal linkage: the same header is compiled in baseline, AVX2 and AVX512
// translation units; never allow a linker to coalesce different ISA bodies.
struct SubSse {
    using V = __m128i;
    static constexpr int columns=16, rows=1;
    static V zero() { return _mm_setzero_si128(); }
    template<int W> static V load(const unsigned char* p, std::size_t) {
        static_assert(W==8 || W==16);
        if constexpr(W==8) return _mm_loadl_epi64(reinterpret_cast<const __m128i*>(p));
        else return _mm_loadu_si128(reinterpret_cast<const __m128i*>(p));
    }
    static V avg(V a,V b) { return _mm_avg_epu8(a,b); }
    static V add(V a,V b) { return _mm_add_epi64(a,b); }
    static V sad(V a,V b) { return _mm_sad_epu8(a,b); }
    static unsigned sum(V a) { return static_cast<unsigned>(_mm_cvtsi128_si32(_mm_add_epi64(a,_mm_srli_si128(a,8)))); }
};
#if defined(__AVX2__)
struct SubAvx2 {
    using V=__m256i;
    static constexpr int columns=32, rows=1;
    static V zero() { return _mm256_setzero_si256(); }
    template<int W> static V load(const unsigned char* p,std::size_t) {
        static_assert(W==24 || W==32);
        if constexpr(W==32) return _mm256_loadu_si256(reinterpret_cast<const __m256i*>(p));
        else return _mm256_inserti128_si256(_mm256_castsi128_si256(SubSse::load<16>(p,0)),SubSse::load<8>(p+16,0),1);
    }
    static V avg(V a,V b) { return _mm256_avg_epu8(a,b); }
    static V add(V a,V b) { return _mm256_add_epi64(a,b); }
    static V sad(V a,V b) { return _mm256_sad_epu8(a,b); }
    static unsigned sum(V a) { return SubSse::sum(_mm_add_epi64(_mm256_castsi256_si128(a),_mm256_extracti128_si256(a,1))); }
};
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
struct SubAvx512Pair {
    using V=__m512i;
    static constexpr int columns=32, rows=2;
    static V zero() { return _mm512_setzero_si512(); }
    template<int W> static V load(const unsigned char* p,std::size_t step) {
        static_assert(W==24 || W==32);
        // Two independent rows; no assumption of contiguous image rows.
        return _mm512_inserti64x4(_mm512_castsi256_si512(SubAvx2::load<W>(p,0)),SubAvx2::load<W>(p+step,0),1);
    }
    static V avg(V a,V b) { return _mm512_avg_epu8(a,b); }
    static V add(V a,V b) { return _mm512_add_epi64(a,b); }
    static V sad(V a,V b) { return _mm512_sad_epu8(a,b); }
    static unsigned sum(V a) { return SubAvx2::sum(_mm256_add_epi64(_mm512_castsi512_si256(a),_mm512_extracti64x4_epi64(a,1))); }
};
#endif

template<class Ops> struct SubAcc {
    using V=typename Ops::V;
    V a0=Ops::zero(), a1=Ops::zero(), a2=Ops::zero(), a3=Ops::zero(),
      a4=Ops::zero(), a5=Ops::zero(), a6=Ops::zero();
    template<int W> void update(const unsigned char* l,const unsigned char* r,std::size_t ls,std::size_t rs) {
        const V f=Ops::template load<W>(l,ls);
        const V left=Ops::template load<W>(r-1,rs), center=Ops::template load<W>(r,rs), right=Ops::template load<W>(r+1,rs);
        const V m=Ops::avg(left,center), p=Ops::avg(center,right);
        a0=Ops::add(a0,Ops::sad(f,Ops::avg(left,m)));
        a1=Ops::add(a1,Ops::sad(f,m));
        a2=Ops::add(a2,Ops::sad(f,Ops::avg(center,m)));
        a3=Ops::add(a3,Ops::sad(f,Ops::avg(center,p)));
        a4=Ops::add(a4,Ops::sad(f,p));
        a5=Ops::add(a5,Ops::sad(f,Ops::avg(right,p)));
        a6=Ops::add(a6,Ops::sad(f,center));
    }
    void store(unsigned short* out, unsigned (&costs)[7]) const {
        // Keep the public scratch layout (low 16 bits); selection uses full costs.
        std::memset(out,0,56*sizeof(*out));
        costs[0]=Ops::sum(a0); out[0]=static_cast<unsigned short>(costs[0]);
        costs[1]=Ops::sum(a1); out[8]=static_cast<unsigned short>(costs[1]);
        costs[2]=Ops::sum(a2); out[16]=static_cast<unsigned short>(costs[2]);
        costs[3]=Ops::sum(a3); out[24]=static_cast<unsigned short>(costs[3]);
        costs[4]=Ops::sum(a4); out[32]=static_cast<unsigned short>(costs[4]);
        costs[5]=Ops::sum(a5); out[40]=static_cast<unsigned short>(costs[5]);
        costs[6]=Ops::sum(a6); out[48]=static_cast<unsigned short>(costs[6]);
    }
};
// Caller has checked the complete logical interpolation footprint. All
// loads here are exact-width, including the 8-byte/24-byte partial cases.
template<class Ops,int W> void subpixelRegister(const unsigned char* l,const unsigned char* r,std::size_t ls,std::size_t rs,float& disp,unsigned short* out) {
    static_assert(W==8 || W==16 || W==24 || W==32);
    SubAcc<Ops> a;
    for(int y=0;y<W;y+=Ops::rows) {
        if constexpr(W<=Ops::columns) a.template update<W>(l+y*ls,r+y*rs,ls,rs);
        else {
            a.template update<Ops::columns>(l+y*ls,r+y*rs,ls,rs);
            a.template update<W-Ops::columns>(l+y*ls+Ops::columns,r+y*rs+Ops::columns,ls,rs);
        }
    }
    unsigned costs[7];
    a.store(out,costs);
    int best=6;
    for(int i=0;i<6;++i) if(costs[i]<costs[best]) best=i;
    if(best<3) disp+=(3-best)*0.25f;
    else if(best<6) disp-=(best-2)*0.25f;
}
} } }
