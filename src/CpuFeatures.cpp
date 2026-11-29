#include <cstdlib>
#include <cstring>
#include <initializer_list>
#include <cstdint>
#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__i386__) || defined(__x86_64__)
#include <cpuid.h>
#endif

namespace mycv {
namespace {
#if defined(_M_IX86) || defined(_M_X64) || defined(__i386__) || defined(__x86_64__)
void cpuid(unsigned leaf, unsigned subleaf, unsigned& a, unsigned& b, unsigned& c, unsigned& d)
{
#if defined(_MSC_VER)
    int regs[4];
    __cpuidex(regs, static_cast<int>(leaf), static_cast<int>(subleaf));
    a = regs[0]; b = regs[1]; c = regs[2]; d = regs[3];
#else
    __cpuid_count(leaf, subleaf, a, b, c, d);
#endif
}
std::uint64_t xcr0()
{
#if defined(_MSC_VER)
    return _xgetbv(0);
#else
    unsigned lo, hi;
    __asm__ volatile("xgetbv" : "=a"(lo), "=d"(hi) : "c"(0u));
    return (std::uint64_t(hi) << 32) | lo;
#endif
}
#endif
struct Caps { bool sse2 = false, avx2 = false, avx512 = false; };
Caps detect()
{
    Caps caps;
#if defined(_M_IX86) || defined(_M_X64) || defined(__i386__) || defined(__x86_64__)
    unsigned a,b,c,d;
    cpuid(0,0,a,b,c,d);
    const unsigned maxleaf = a;
    if (maxleaf < 1) return caps;
    cpuid(1,0,a,b,c,d);
    caps.sse2 = (d & (1u << 26)) != 0;
    const unsigned need = (1u << 26) | (1u << 27) | (1u << 28);
    if (maxleaf < 7 || (c & need) != need) return caps;
    const auto state = xcr0();
    if ((state & 0x6u) != 0x6u) return caps;
    cpuid(7,0,a,b,c,d);
    caps.avx2 = (b & (1u << 5)) != 0;
    const unsigned zmm = (1u << 16) | (1u << 30) | (1u << 31);
    caps.avx512 = caps.avx2 && (state & 0xE6u) == 0xE6u && (b & zmm) == zmm;
#endif
    return caps;
}
const Caps& caps() { static const Caps result = detect(); return result; }
[[maybe_unused]] bool enabled(const char* name)
{
    const char* v = std::getenv(name);
    if (!v) return true;
    for (const char* yes : {"1", "true", "True", "TRUE", "on", "ON", "yes", "YES"})
        if (std::strcmp(v, yes) == 0) return true;
    return false;
}
}
bool cpuHasSSE2() { return caps().sse2; }
bool cpuHasAVX2()
{
#ifdef SSBM_USE_AVX2
    return caps().avx2 && enabled("SSBM_FORCE_AVX2");
#else
    return false;
#endif
}
bool cpuHasAVX512()
{
#ifdef SSBM_USE_AVX512
    return caps().avx512 && enabled("SSBM_FORCE_AVX512");
#else
    return false;
#endif
}
}
