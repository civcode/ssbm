#include "SimdKernels.h"

#include <immintrin.h>

#include <algorithm>
#include <climits>
#include <cstring>

namespace mycv
{
namespace detail
{
namespace
{

__mmask64 mask64(int count)
{
	return count >= 64 ? static_cast<__mmask64>(~0ull)
		: static_cast<__mmask64>((1ull << count) - 1ull);
}

__mmask32 mask32(int count)
{
	return count >= 32 ? static_cast<__mmask32>(~0u)
		: static_cast<__mmask32>((1u << count) - 1u);
}

std::uint32_t sad512(__m512i left, __m512i right)
{
	const __m512i sad = _mm512_sad_epu8(left, right);
	alignas(64) std::uint64_t lanes[8];
	_mm512_store_si512(reinterpret_cast<__m512i*>(lanes), sad);
	std::uint64_t sum = 0;
	for(int i = 0; i < 8; ++i)
		sum += lanes[i];
	return static_cast<std::uint32_t>(sum);
}

void accumulateSubpixel512(const std::uint8_t* left, const std::uint8_t* right,
	int count, std::uint32_t* costs)
{
	const __mmask64 mask = mask64(count);
	const __m512i left_values = _mm512_maskz_loadu_epi8(mask, left);
	for(int n = -1; n < 2; ++n)
	{
		if(n == 1)
		{
			const __m512i direct = _mm512_maskz_loadu_epi8(mask, right + n);
			costs[6] += sad512(left_values, direct);
		}
		else
		{
			const __m512i first = _mm512_maskz_loadu_epi8(mask, right + n);
			const __m512i second = _mm512_maskz_loadu_epi8(mask, right + n + 1);
			const __m512i middle = _mm512_avg_epu8(first, second);
			const int base = 3 * (n + 1);
			costs[base] += sad512(left_values, _mm512_avg_epu8(first, middle));
			costs[base + 1] += sad512(left_values, middle);
			costs[base + 2] += sad512(left_values, _mm512_avg_epu8(second, middle));
		}
	}
}

} // namespace

void computeSadAVX512(const std::uint8_t* feat_data, std::size_t feat_step,
	const std::uint8_t* ref_data, std::size_t ref_step,
	int mrow, int i_start, int i_end, int i_feat, int sad_ws,
	std::uint32_t* sad32, std::uint16_t* sad16)
{
	const int wsh = sad_ws / 2;
	const int drange = i_end >= i_start ? i_end - i_start + 1 : i_start - i_end + 1;
	const int h_shift = i_feat >= i_start ? i_feat - i_start : i_start - i_feat;
	const bool overflow_possible = static_cast<std::uint64_t>(sad_ws) *
		static_cast<std::uint64_t>(sad_ws) * 255u > USHRT_MAX;
	bool copied_sad16 = false;
	int nloops = 0;
	std::memset(sad16, 0, static_cast<std::size_t>(drange) * sizeof(*sad16));

	for(int m = mrow - wsh; m <= mrow + wsh; ++m)
	{
		const std::uint8_t* ref = ref_data + static_cast<std::size_t>(m) * ref_step;
		const std::uint8_t* feat = feat_data + static_cast<std::size_t>(m) * feat_step;
		for(int n = i_start - wsh; n <= i_start + wsh; ++n)
		{
			const __m512i feature = _mm512_set1_epi8(static_cast<char>(feat[n + h_shift]));
			for(int d = 0; d < drange; d += 64)
			{
				const int count = std::min(64, drange - d);
				const __m512i reference = _mm512_maskz_loadu_epi8(mask64(count), ref + n + d);
				const __m512i diff = _mm512_adds_epu8(
					_mm512_subs_epu8(reference, feature), _mm512_subs_epu8(feature, reference));
				const int low_count = std::min(32, count);
				const __m256i diff_low = _mm512_castsi512_si256(diff);
				__m512i sad_low = _mm512_maskz_loadu_epi16(mask32(low_count), sad16 + d);
				sad_low = _mm512_add_epi16(sad_low, _mm512_cvtepu8_epi16(diff_low));
				_mm512_mask_storeu_epi16(sad16 + d, mask32(low_count), sad_low);

				if(count > 32)
				{
					const int high_count = count - 32;
					const __m256i diff_high = _mm512_extracti64x4_epi64(diff, 1);
					__m512i sad_high = _mm512_maskz_loadu_epi16(mask32(high_count), sad16 + d + 32);
					sad_high = _mm512_add_epi16(sad_high, _mm512_cvtepu8_epi16(diff_high));
					_mm512_mask_storeu_epi16(sad16 + d + 32, mask32(high_count), sad_high);
				}
			}
			++nloops;
		}
		if(overflow_possible && (static_cast<std::uint64_t>(nloops) +
			static_cast<std::uint64_t>(sad_ws)) * 255u > USHRT_MAX)
		{
			for(int i = 0; i < drange; ++i)
				sad32[i] += static_cast<std::uint32_t>(sad16[i]);
			std::memset(sad16, 0, static_cast<std::size_t>(drange) * sizeof(*sad16));
			nloops = 0;
			copied_sad16 = true;
		}
	}
	if(!overflow_possible || !copied_sad16)
		for(int i = 0; i < drange; ++i)
			sad32[i] = static_cast<std::uint32_t>(sad16[i]);
}

void computeSubpixelCostsAVX512(const std::uint8_t* left_data, std::size_t left_step,
	const std::uint8_t* right_data, std::size_t right_step,
	int mrow, int i_start, int disparity, int window_size, std::uint16_t* sad16)
{
	std::uint32_t costs[7] = {0, 0, 0, 0, 0, 0, 0};
	std::memset(sad16, 0, 7 * 8 * sizeof(*sad16));
	const int effective_width = (window_size + 15) & ~15;
	const int wsh = window_size / 2;
	for(int m = mrow - wsh + 1; m <= mrow + wsh; ++m)
	{
		const std::uint8_t* left = left_data + static_cast<std::size_t>(m) * left_step + i_start;
		const std::uint8_t* right = right_data + static_cast<std::size_t>(m) * right_step +
			i_start - disparity;
		accumulateSubpixel512(left, right, effective_width, costs);
	}
	for(int i = 0; i < 7; ++i)
		sad16[8 * i] = static_cast<std::uint16_t>(costs[i]);
}

int prefilterRowPairAVX512(const std::uint8_t* srow0, const std::uint8_t* srow1,
	const std::uint8_t* srow2, const std::uint8_t* srow3,
	std::uint8_t* drow0, std::uint8_t* drow1, int x, int width, int ftzero)
{
	(void)srow3;
	const __m512i ftz = _mm512_set1_epi16(static_cast<short>(ftzero));
	const __m512i ftz2 = _mm512_set1_epi8(static_cast<char>(ftzero * 2));
	const __m512i order = _mm512_set_epi64(7, 5, 3, 1, 6, 4, 2, 0);
	for(; x <= width - 33; x += 32)
	{
		const __m512i c0 = _mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow0 + x - 1)));
		const __m512i c1 = _mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow1 + x - 1)));
		const __m512i c2 = _mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow2 + x - 1)));
		const __m512i d0 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow0 + x + 1))), c0);
		const __m512i d1 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow1 + x + 1))), c1);
		const __m512i d2 = _mm512_sub_epi16(_mm512_cvtepu8_epi16(
			_mm256_loadu_si256(reinterpret_cast<const __m256i*>(srow2 + x + 1))), c2);
		const __m512i v0 = _mm512_add_epi16(d0, _mm512_add_epi16(d2, _mm512_add_epi16(d1, d1)));
		const __m512i v1 = _mm512_add_epi16(d1, _mm512_add_epi16(d2, _mm512_add_epi16(d2, d2)));
		__m512i packed = _mm512_packus_epi16(_mm512_add_epi16(v0, ftz), _mm512_add_epi16(v1, ftz));
		packed = _mm512_min_epu8(packed, ftz2);
		packed = _mm512_permutexvar_epi64(order, packed);
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(drow0 + x), _mm512_castsi512_si256(packed));
		_mm256_storeu_si256(reinterpret_cast<__m256i*>(drow1 + x), _mm512_extracti64x4_epi64(packed, 1));
	}
	return prefilterRowPairAVX2(srow0, srow1, srow2, srow3, drow0, drow1, x, width, ftzero);
}

} // namespace detail
} // namespace mycv
