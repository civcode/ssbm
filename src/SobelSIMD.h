#pragma once
#include <immintrin.h>
namespace mycv { namespace detail { namespace {
#if defined(__AVX2__)
inline void sobelPackAvx2(__m256i a,__m256i b,__m256i bias,__m256i cap,unsigned char* d0,unsigned char* d1) {
    // PACKUSWB produces [a0,b0,a1,b1] in 64-bit groups; reorder to rows.
    const __m256i p=_mm256_packus_epi16(_mm256_add_epi16(a,bias),_mm256_add_epi16(b,bias));
    const __m256i q=_mm256_min_epu8(_mm256_permute4x64_epi64(p,0xd8),cap);
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d0),_mm256_castsi256_si128(q));
    _mm_storeu_si128(reinterpret_cast<__m128i*>(d1),_mm256_extracti128_si256(q,1));
}
#endif
#if defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VL__)
inline __m256i sobelNarrowAvx512(__m512i a,__m512i bias,__m512i cap) {
    // Signed clamp then truncate: equal to PACKUSWB followed by unsigned min.
    const __m512i v=_mm512_max_epi16(_mm512_setzero_si512(),_mm512_min_epi16(_mm512_add_epi16(a,bias),cap));
    return _mm512_cvtepi16_epi8(v);
}
#endif
} } }
