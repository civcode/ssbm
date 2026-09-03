#include "SimdKernels.h"

#include <immintrin.h>

#include <climits>
#include <cstring>

namespace mycv
{
namespace detail
{
namespace
{

std::uint32_t sad128(__m128i left, __m128i right)
{
	const __m128i sad = _mm_sad_epu8(left, right);
	alignas(16) std::uint64_t lanes[2];
	_mm_store_si128(reinterpret_cast<__m128i*>(lanes), sad);
	return static_cast<std::uint32_t>(lanes[0] + lanes[1]);
}

std::uint32_t sad256(__m256i left, __m256i right)
{
	const __m256i sad = _mm256_sad_epu8(left, right);
	alignas(32) std::uint64_t lanes[4];
	_mm256_store_si256(reinterpret_cast<__m256i*>(lanes), sad);
	return static_cast<std::uint32_t>(lanes[0] + lanes[1] + lanes[2] + lanes[3]);
}

void accumulateSubpixel128(const std::uint8_t* left, const std::uint8_t* right,
	std::uint32_t* costs)
{
	const __m128i left_values = _mm_loadu_si128(reinterpret_cast<const __m128i*>(left));
	for(int n = -1; n < 2; ++n)
	{
		if(n == 1)
		{
			costs[6] += sad128(left_values,
				_mm_loadu_si128(reinterpret_cast<const __m128i*>(right + n)));
		}
		else
		{
			const __m128i first = _mm_loadu_si128(reinterpret_cast<const __m128i*>(right + n));
			const __m128i second = _mm_loadu_si128(reinterpret_cast<const __m128i*>(right + n + 1));
			const __m128i middle = _mm_avg_epu8(first, second);
			const int base = 3 * (n + 1);
			costs[base] += sad128(left_values, _mm_avg_epu8(first, middle));
			costs[base + 1] += sad128(left_values, middle);
			costs[base + 2] += sad128(left_values, _mm_avg_epu8(second, middle));
		}
	}
}

void accumulateSubpixel256(const std::uint8_t* left, const std::uint8_t* right,
	std::uint32_t* costs)
{
	const __m256i left_values = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(left));
	for(int n = -1; n < 2; ++n)
	{
		if(n == 1)
		{
			costs[6] += sad256(left_values,
				_mm256_loadu_si256(reinterpret_cast<const __m256i*>(right + n)));
		}
		else
		{
			const __m256i first = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right + n));
			const __m256i second = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(right + n + 1));
			const __m256i middle = _mm256_avg_epu8(first, second);
			const int base = 3 * (n + 1);
			costs[base] += sad256(left_values, _mm256_avg_epu8(first, middle));
			costs[base + 1] += sad256(left_values, middle);
			costs[base + 2] += sad256(left_values, _mm256_avg_epu8(second, middle));
		}
	}
}

void accumulateSad128(const std::uint8_t* ref, __m128i feature, std::uint16_t* sad)
{
	const __m128i zero = _mm_setzero_si128();
	const __m128i reference = _mm_loadu_si128(reinterpret_cast<const __m128i*>(ref));
	const __m128i diff = _mm_adds_epu8(
		_mm_subs_epu8(reference, feature), _mm_subs_epu8(feature, reference));
	__m128i low = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sad));
	__m128i high = _mm_loadu_si128(reinterpret_cast<const __m128i*>(sad + 8));
	low = _mm_add_epi16(low, _mm_unpacklo_epi8(diff, zero));
	high = _mm_add_epi16(high, _mm_unpackhi_epi8(diff, zero));
	_mm_storeu_si128(reinterpret_cast<__m128i*>(sad), low);
	_mm_storeu_si128(reinterpret_cast<__m128i*>(sad + 8), high);
}

} // namespace

void computeSadAVX2(const std::uint8_t* feat_data, std::size_t feat_step,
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
			const std::uint8_t feature_value = feat[n + h_shift];
			const __m256i feature = _mm256_set1_epi8(static_cast<char>(feature_value));
			int d = 0;
			for(; d <= drange - 32; d += 32)
			{
				const __m256i reference = _mm256_loadu_si256(
					reinterpret_cast<const __m256i*>(ref + n + d));
				const __m256i diff = _mm256_adds_epu8(
					_mm256_subs_epu8(reference, feature), _mm256_subs_epu8(feature, reference));
				const __m128i diff_low = _mm256_castsi256_si128(diff);
				const __m128i diff_high = _mm256_extracti128_si256(diff, 1);
				__m256i sad_low = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sad16 + d));
				__m256i sad_high = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(sad16 + d + 16));
				sad_low = _mm256_add_epi16(sad_low, _mm256_cvtepu8_epi16(diff_low));
				sad_high = _mm256_add_epi16(sad_high, _mm256_cvtepu8_epi16(diff_high));
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(sad16 + d), sad_low);
				_mm256_storeu_si256(reinterpret_cast<__m256i*>(sad16 + d + 16), sad_high);
			}
			if(d < drange)
				accumulateSad128(ref + n + d, _mm_set1_epi8(static_cast<char>(feature_value)), sad16 + d);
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

void computeSubpixelCostsAVX2(const std::uint8_t* left_data, std::size_t left_step,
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
		int d = 0;
		for(; d <= effective_width - 32; d += 32)
			accumulateSubpixel256(left + d, right + d, costs);
		for(; d < effective_width; d += 16)
			accumulateSubpixel128(left + d, right + d, costs);
	}
	for(int i = 0; i < 7; ++i)
		sad16[8 * i] = static_cast<std::uint16_t>(costs[i]);
}

int prefilterRowPairAVX2(const std::uint8_t* srow0, const std::uint8_t* srow1,
	const std::uint8_t* srow2, const std::uint8_t* srow3,
	std::uint8_t* drow0, std::uint8_t* drow1, int x, int width, int ftzero)
{
	(void)srow3;
	const __m256i ftz = _mm256_set1_epi16(static_cast<short>(ftzero));
	const __m256i ftz2 = _mm256_set1_epi8(static_cast<char>(ftzero * 2));
	for(; x <= width - 17; x += 16)
	{
		const __m256i c0 = _mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow0 + x - 1)));
		const __m256i c1 = _mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow1 + x - 1)));
		const __m256i c2 = _mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow2 + x - 1)));
		const __m256i d0 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow0 + x + 1))), c0);
		const __m256i d1 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow1 + x + 1))), c1);
		const __m256i d2 = _mm256_sub_epi16(_mm256_cvtepu8_epi16(
			_mm_loadu_si128(reinterpret_cast<const __m128i*>(srow2 + x + 1))), c2);
		const __m256i v0 = _mm256_add_epi16(d0, _mm256_add_epi16(d2, _mm256_add_epi16(d1, d1)));
		const __m256i v1 = _mm256_add_epi16(d1, _mm256_add_epi16(d2, _mm256_add_epi16(d2, d2)));
		__m256i packed = _mm256_packus_epi16(_mm256_add_epi16(v0, ftz), _mm256_add_epi16(v1, ftz));
		packed = _mm256_min_epu8(packed, ftz2);
		packed = _mm256_permute4x64_epi64(packed, _MM_SHUFFLE(3, 1, 2, 0));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(drow0 + x), _mm256_castsi256_si128(packed));
		_mm_storeu_si128(reinterpret_cast<__m128i*>(drow1 + x), _mm256_extracti128_si256(packed, 1));
	}
	return prefilterRowPairSSE(srow0, srow1, srow2, srow3, drow0, drow1, x, width, ftzero);
}

} // namespace detail
} // namespace mycv
