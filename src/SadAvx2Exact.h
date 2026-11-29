#pragma once
#include "SadSlidingPartial.h"

#if defined(__AVX2__)
namespace mycv { namespace detail { namespace {
// Fixed byte counts avoid variable-length memcpy in the inner loop. Only
// lanes 0..N-1 contribute to the output; remaining lanes are discarded.
template<int N> struct PartialMpsadExact {
    static_assert(N>=1 && N<8);
    template<int Bytes> static __m128i load(const unsigned char* p) {
        alignas(16) unsigned char buf[16]={};
        std::memcpy(buf,p,Bytes);
        return _mm_load_si128(reinterpret_cast<const __m128i*>(buf));
    }
    template<bool Padded> static __m128i group(const unsigned char* r,int) {
        if constexpr(Padded) return _mm_loadu_si128(reinterpret_cast<const __m128i*>(r));
        else return load<N+3>(r);
    }
    static __m128i bytes(const unsigned char* r,int) { return load<N>(r); }
    static __m128i sad(__m128i f,__m128i r) { return _mm_mpsadbw_epu8(r,f,0); }
    static void store(unsigned* out,__m256i v,int) {
        alignas(32) unsigned words[8];
        _mm256_store_si256(reinterpret_cast<__m256i*>(words),v);
        std::memcpy(out,words,N*sizeof(unsigned));
    }
};
template<int N> inline void sadShortAvx2(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,int spare,unsigned* out)
{
    if(spare>=13-N) sadSlidingGroup<PartialMpsadExact<N>,true,N>(f,fs,r,rs,ws,N,out);
    else sadSlidingGroup<PartialMpsadExact<N>,false,N>(f,fs,r,rs,ws,N,out);
}
// count=1..15. For 9..15 use two overlapping eight-candidate groups;
// overlap stores repeat identical SAD values, with no output overrun.
inline void sadExactPartialAvx2(const unsigned char* f,std::size_t fs,
        const unsigned char* r,std::size_t rs,int ws,int count,int spare,unsigned* out)
{
    if(count>=8) {
        sadSliding8Avx2(f,fs,r,rs,ws,spare+count-8,out);
        if(count>8) sadSliding8Avx2(f,fs,r+count-8,rs,ws,spare,out+count-8);
        return;
    }
    switch(count) {
    case 1: sadShortAvx2<1>(f,fs,r,rs,ws,spare,out); break;
    case 2: sadShortAvx2<2>(f,fs,r,rs,ws,spare,out); break;
    case 3: sadShortAvx2<3>(f,fs,r,rs,ws,spare,out); break;
    case 4: sadShortAvx2<4>(f,fs,r,rs,ws,spare,out); break;
    case 5: sadShortAvx2<5>(f,fs,r,rs,ws,spare,out); break;
    case 6: sadShortAvx2<6>(f,fs,r,rs,ws,spare,out); break;
    case 7: sadShortAvx2<7>(f,fs,r,rs,ws,spare,out); break;
    }
}
} } }
#endif
