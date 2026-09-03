#include "SimdKernels.h"

#include <cstdlib>
#include <cstring>

#if defined(_MSC_VER)
#include <intrin.h>
#elif defined(__GNUC__) || defined(__clang__)
#include <cpuid.h>
#else
#error "ssbm runtime SIMD dispatch requires an x86 compiler with CPUID support"
#endif

namespace mycv
{
namespace detail
{
namespace
{

struct CpuidRegisters
{
	std::uint32_t eax;
	std::uint32_t ebx;
	std::uint32_t ecx;
	std::uint32_t edx;
};

CpuidRegisters cpuid(std::uint32_t leaf, std::uint32_t subleaf)
{
	CpuidRegisters result = {0, 0, 0, 0};
#if defined(_MSC_VER)
	int registers[4];
	__cpuidex(registers, static_cast<int>(leaf), static_cast<int>(subleaf));
	result.eax = static_cast<std::uint32_t>(registers[0]);
	result.ebx = static_cast<std::uint32_t>(registers[1]);
	result.ecx = static_cast<std::uint32_t>(registers[2]);
	result.edx = static_cast<std::uint32_t>(registers[3]);
#else
	__cpuid_count(leaf, subleaf, result.eax, result.ebx, result.ecx, result.edx);
#endif
	return result;
}

std::uint64_t readXcr0()
{
#if defined(_MSC_VER)
	return static_cast<std::uint64_t>(_xgetbv(0));
#else
	std::uint32_t eax;
	std::uint32_t edx;
	__asm__ volatile(".byte 0x0f, 0x01, 0xd0" : "=a"(eax), "=d"(edx) : "c"(0));
	return (static_cast<std::uint64_t>(edx) << 32) | eax;
#endif
}

SimdLevel detectMaximumSimdLevel()
{
	const CpuidRegisters leaf0 = cpuid(0, 0);
	if(leaf0.eax < 1)
		return SimdLevel::SSE;

	const CpuidRegisters leaf1 = cpuid(1, 0);
	const bool osxsave = (leaf1.ecx & (1u << 27)) != 0;
	const bool avx_cpu = (leaf1.ecx & (1u << 28)) != 0;
	if(!osxsave || !avx_cpu)
		return SimdLevel::SSE;

	const std::uint64_t xcr0 = readXcr0();
	if((xcr0 & 0x6u) != 0x6u)
		return SimdLevel::SSE;

	if(leaf0.eax < 7)
		return SimdLevel::AVX;

	const CpuidRegisters leaf7 = cpuid(7, 0);
	const bool avx2 = (leaf7.ebx & (1u << 5)) != 0;
	if(!avx2)
		return SimdLevel::AVX;

	const bool avx512f = (leaf7.ebx & (1u << 16)) != 0;
	const bool avx512bw = (leaf7.ebx & (1u << 30)) != 0;
	const bool avx512_os_state = (xcr0 & 0xe6u) == 0xe6u;
	if(avx512f && avx512bw && avx512_os_state)
		return SimdLevel::AVX512;

	return SimdLevel::AVX2;
}

bool parseRequestedLevel(const char* value, SimdLevel& level)
{
	if(value == nullptr || value[0] == '\0' || std::strcmp(value, "auto") == 0)
		return false;
	if(std::strcmp(value, "sse") == 0 || std::strcmp(value, "sse2") == 0)
		level = SimdLevel::SSE;
	else if(std::strcmp(value, "avx") == 0)
		level = SimdLevel::AVX;
	else if(std::strcmp(value, "avx2") == 0)
		level = SimdLevel::AVX2;
	else if(std::strcmp(value, "avx512") == 0 || std::strcmp(value, "avx-512") == 0 ||
		std::strcmp(value, "avx512bw") == 0)
		level = SimdLevel::AVX512;
	else
		return false;
	return true;
}

} // namespace

const char* simdLevelName(SimdLevel level)
{
	switch(level)
	{
	case SimdLevel::AVX512: return "avx512";
	case SimdLevel::AVX2: return "avx2";
	case SimdLevel::AVX: return "avx";
	case SimdLevel::SSE: return "sse";
	}
	return "sse";
}

SimdLevel maximumSupportedSimdLevel()
{
	static const SimdLevel maximum = detectMaximumSimdLevel();
	return maximum;
}

bool simdLevelSupported(SimdLevel level)
{
	return static_cast<int>(level) <= static_cast<int>(maximumSupportedSimdLevel());
}

const SimdKernels& kernelsForLevel(SimdLevel level)
{
	static const SimdKernels sse = {
		SimdLevel::SSE, "sse", computeSadSSE, computeSubpixelCostsSSE, prefilterRowPairSSE};
	static const SimdKernels avx = {
		SimdLevel::AVX, "avx", computeSadAVX, computeSubpixelCostsAVX, prefilterRowPairAVX};
	static const SimdKernels avx2 = {
		SimdLevel::AVX2, "avx2", computeSadAVX2, computeSubpixelCostsAVX2, prefilterRowPairAVX2};
	static const SimdKernels avx512 = {
		SimdLevel::AVX512, "avx512", computeSadAVX512, computeSubpixelCostsAVX512, prefilterRowPairAVX512};

	switch(level)
	{
	case SimdLevel::AVX512: return avx512;
	case SimdLevel::AVX2: return avx2;
	case SimdLevel::AVX: return avx;
	case SimdLevel::SSE: return sse;
	}
	return sse;
}

const SimdKernels& selectedSimdKernels()
{
	static const SimdKernels* selected = []() -> const SimdKernels*
	{
		const SimdLevel maximum = maximumSupportedSimdLevel();
		SimdLevel requested = maximum;
		if(parseRequestedLevel(std::getenv("SSBM_SIMD"), requested) && simdLevelSupported(requested))
			return &kernelsForLevel(requested);
		return &kernelsForLevel(maximum);
	}();
	return *selected;
}

} // namespace detail
} // namespace mycv
