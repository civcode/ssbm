#ifndef SSBM_SIMD_KERNELS_H
#define SSBM_SIMD_KERNELS_H

#include <cstddef>
#include <cstdint>

namespace mycv
{
namespace detail
{

enum class SimdLevel
{
	SSE = 0,
	AVX = 1,
	AVX2 = 2,
	AVX512 = 3
};

using ComputeSadFunction = void (*)(
	const std::uint8_t* feat_data, std::size_t feat_step,
	const std::uint8_t* ref_data, std::size_t ref_step,
	int mrow, int i_start, int i_end, int i_feat, int sad_ws,
	std::uint32_t* sad32, std::uint16_t* sad16);

using ComputeSubpixelCostsFunction = void (*)(
	const std::uint8_t* left_data, std::size_t left_step,
	const std::uint8_t* right_data, std::size_t right_step,
	int mrow, int i_start, int disparity, int window_size,
	std::uint16_t* sad16);

using PrefilterRowPairFunction = int (*)(
	const std::uint8_t* srow0, const std::uint8_t* srow1,
	const std::uint8_t* srow2, const std::uint8_t* srow3,
	std::uint8_t* drow0, std::uint8_t* drow1,
	int x, int width, int ftzero);

struct SimdKernels
{
	SimdLevel level;
	const char* name;
	ComputeSadFunction compute_sad;
	ComputeSubpixelCostsFunction compute_subpixel_costs;
	PrefilterRowPairFunction prefilter_row_pair;
};

const SimdKernels& kernelsForLevel(SimdLevel level);
const SimdKernels& selectedSimdKernels();
SimdLevel maximumSupportedSimdLevel();
bool simdLevelSupported(SimdLevel level);
const char* simdLevelName(SimdLevel level);

void computeSadSSE(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, int, std::uint32_t*, std::uint16_t*);
void computeSadAVX(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, int, std::uint32_t*, std::uint16_t*);
void computeSadAVX2(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, int, std::uint32_t*, std::uint16_t*);
void computeSadAVX512(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, int, std::uint32_t*, std::uint16_t*);

void computeSubpixelCostsSSE(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, std::uint16_t*);
void computeSubpixelCostsAVX(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, std::uint16_t*);
void computeSubpixelCostsAVX2(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, std::uint16_t*);
void computeSubpixelCostsAVX512(const std::uint8_t*, std::size_t, const std::uint8_t*, std::size_t,
	int, int, int, int, std::uint16_t*);

int prefilterRowPairSSE(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
	std::uint8_t*, std::uint8_t*, int, int, int);
int prefilterRowPairAVX(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
	std::uint8_t*, std::uint8_t*, int, int, int);
int prefilterRowPairAVX2(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
	std::uint8_t*, std::uint8_t*, int, int, int);
int prefilterRowPairAVX512(const std::uint8_t*, const std::uint8_t*, const std::uint8_t*, const std::uint8_t*,
	std::uint8_t*, std::uint8_t*, int, int, int);

} // namespace detail
} // namespace mycv

#endif
