#include "SimdKernels.h"

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <vector>

namespace
{

std::uint32_t nextRandom(std::uint32_t& state)
{
	state = state * 1664525u + 1013904223u;
	return state;
}

bool compareBytes(const char* label, mycv::detail::SimdLevel level,
	const void* expected, const void* actual, std::size_t size)
{
	if(std::memcmp(expected, actual, size) == 0)
		return true;
	std::fprintf(stderr, "%s mismatch for %s\n", label, mycv::detail::simdLevelName(level));
	return false;
}

mycv::detail::SimdLevel parseLevel(const char* name)
{
	if(std::strcmp(name, "avx512") == 0) return mycv::detail::SimdLevel::AVX512;
	if(std::strcmp(name, "avx2") == 0) return mycv::detail::SimdLevel::AVX2;
	if(std::strcmp(name, "avx") == 0) return mycv::detail::SimdLevel::AVX;
	return mycv::detail::SimdLevel::SSE;
}

void referenceSad(const std::uint8_t* feat_data, std::size_t feat_step,
	const std::uint8_t* ref_data, std::size_t ref_step,
	int mrow, int i_start, int i_end, int i_feat, int sad_ws,
	std::uint32_t* sad32, std::uint16_t* sad16)
{
	const int drange = i_end - i_start + 1;
	const int wsh = sad_ws / 2;
	const int h_shift = i_feat - i_start;
	const bool overflow_possible = sad_ws * sad_ws * 255 > 65535;
	bool copied = false;
	int nloops = 0;
	std::fill(sad16, sad16 + drange, 0);
	for(int m = mrow - wsh; m <= mrow + wsh; ++m)
	{
		const std::uint8_t* feat = feat_data + static_cast<std::size_t>(m) * feat_step;
		const std::uint8_t* ref = ref_data + static_cast<std::size_t>(m) * ref_step;
		for(int n = i_start - wsh; n <= i_start + wsh; ++n)
		{
			for(int d = 0; d < drange; ++d)
			{
				const int delta = static_cast<int>(ref[n + d]) - static_cast<int>(feat[n + h_shift]);
				sad16[d] = static_cast<std::uint16_t>(sad16[d] + (delta < 0 ? -delta : delta));
			}
			++nloops;
		}
		if(overflow_possible && (nloops + sad_ws) * 255 > 65535)
		{
			for(int d = 0; d < drange; ++d)
				sad32[d] += sad16[d];
			std::fill(sad16, sad16 + drange, 0);
			nloops = 0;
			copied = true;
		}
	}
	if(!overflow_possible || !copied)
		for(int d = 0; d < drange; ++d)
			sad32[d] = sad16[d];
}

int roundedAverage(int first, int second)
{
	return (first + second + 1) / 2;
}

void referenceSubpixelCosts(const std::uint8_t* left_data, std::size_t left_step,
	const std::uint8_t* right_data, std::size_t right_step,
	int mrow, int i_start, int disparity, int window_size, std::uint16_t* sad16)
{
	std::uint32_t costs[7] = {0, 0, 0, 0, 0, 0, 0};
	std::fill(sad16, sad16 + 7 * 8, 0);
	const int effective_width = (window_size + 15) & ~15;
	const int wsh = window_size / 2;
	for(int m = mrow - wsh + 1; m <= mrow + wsh; ++m)
	{
		const std::uint8_t* left = left_data + static_cast<std::size_t>(m) * left_step + i_start;
		const std::uint8_t* right = right_data + static_cast<std::size_t>(m) * right_step +
			i_start - disparity;
		for(int d = 0; d < effective_width; ++d)
		{
			for(int n = -1; n < 1; ++n)
			{
				const int first = right[d + n];
				const int second = right[d + n + 1];
				const int middle = roundedAverage(first, second);
				const int candidates[3] = {
					roundedAverage(first, middle), middle, roundedAverage(second, middle)};
				for(int candidate = 0; candidate < 3; ++candidate)
				{
					const int delta = static_cast<int>(left[d]) - candidates[candidate];
					costs[3 * (n + 1) + candidate] += delta < 0 ? -delta : delta;
				}
			}
			const int direct_delta = static_cast<int>(left[d]) - static_cast<int>(right[d + 1]);
			costs[6] += direct_delta < 0 ? -direct_delta : direct_delta;
		}
	}
	for(int i = 0; i < 7; ++i)
		sad16[8 * i] = static_cast<std::uint16_t>(costs[i]);
}

int referencePrefilter(const std::uint8_t* srow0, const std::uint8_t* srow1,
	const std::uint8_t* srow2, std::uint8_t* drow0, std::uint8_t* drow1,
	int x, int width, int ftzero)
{
	for(; x <= width - 9; x += 8)
	{
		for(int i = 0; i < 8; ++i)
		{
			const int position = x + i;
			const int d0 = srow0[position + 1] - srow0[position - 1];
			const int d1 = srow1[position + 1] - srow1[position - 1];
			const int d2 = srow2[position + 1] - srow2[position - 1];
			const int value0 = std::max(0, std::min(255, d0 + 2 * d1 + d2 + ftzero));
			const int value1 = std::max(0, std::min(255, d1 + 3 * d2 + ftzero));
			drow0[position] = static_cast<std::uint8_t>(std::min(value0, 2 * ftzero));
			drow1[position] = static_cast<std::uint8_t>(std::min(value1, 2 * ftzero));
		}
	}
	return x;
}

} // namespace

int main(int argc, char** argv)
{
	using mycv::detail::SimdLevel;
	const SimdLevel maximum = mycv::detail::maximumSupportedSimdLevel();
	const mycv::detail::SimdKernels& selected = mycv::detail::selectedSimdKernels();
	if(argc > 1)
	{
		const SimdLevel requested = parseLevel(argv[1]);
		const SimdLevel expected = mycv::detail::simdLevelSupported(requested) ? requested : maximum;
		if(selected.level != expected)
		{
			std::fprintf(stderr, "dispatch selected %s, expected %s\n", selected.name,
				mycv::detail::simdLevelName(expected));
			return 1;
		}
	}

	const int height = 96;
	const int width = 320;
	const int stride = 333;
	std::vector<std::uint8_t> left(static_cast<std::size_t>(height) * stride);
	std::vector<std::uint8_t> right(static_cast<std::size_t>(height) * stride);
	std::uint32_t random_state = 0x12345678u;
	for(std::size_t i = 0; i < left.size(); ++i)
	{
		left[i] = static_cast<std::uint8_t>(nextRandom(random_state) >> 24);
		right[i] = static_cast<std::uint8_t>(nextRandom(random_state) >> 24);
	}

	for(int level_value = static_cast<int>(SimdLevel::SSE);
		level_value <= static_cast<int>(maximum); ++level_value)
	{
		const SimdLevel level = static_cast<SimdLevel>(level_value);
		const mycv::detail::SimdKernels& kernels = mycv::detail::kernelsForLevel(level);

		for(const int sad_window : {15, 17})
		{
			for(int drange = 16; drange <= 112; drange += 16)
			{
				const int i_feat = 180;
				const int i_start = i_feat - drange + 1;
				std::vector<std::uint32_t> expected32(drange, 0);
				std::vector<std::uint32_t> actual32(drange, 0);
				std::vector<std::uint16_t> expected16(drange, 0);
				std::vector<std::uint16_t> actual16(drange, 0);
				referenceSad(left.data(), stride, right.data(), stride, 48,
					i_start, i_feat, i_feat, sad_window, expected32.data(), expected16.data());
				kernels.compute_sad(left.data(), stride, right.data(), stride, 48,
					i_start, i_feat, i_feat, sad_window, actual32.data(), actual16.data());
				if(!compareBytes("SAD", level, expected32.data(), actual32.data(),
					expected32.size() * sizeof(expected32[0])))
					return 2;
			}
		}

		for(const int subpixel_window : {8, 16, 24, 32})
		{
			std::uint16_t expected[7 * 8];
			std::uint16_t actual[7 * 8];
			const int i_start = 160 - subpixel_window / 2 + 1;
			referenceSubpixelCosts(left.data(), stride, right.data(), stride,
				48, i_start, 31, subpixel_window, expected);
			kernels.compute_subpixel_costs(left.data(), stride, right.data(), stride,
				48, i_start, 31, subpixel_window, actual);
			if(!compareBytes("subpixel SAD", level, expected, actual, sizeof(expected)))
				return 3;
		}

		for(const int row_width : {10, 18, 34, 67, 128, width})
		{
			std::vector<std::uint8_t> expected0(row_width, 0xa5);
			std::vector<std::uint8_t> expected1(row_width, 0xa5);
			std::vector<std::uint8_t> actual0(row_width, 0xa5);
			std::vector<std::uint8_t> actual1(row_width, 0xa5);
			const std::uint8_t* row0 = left.data() + 20 * stride;
			const std::uint8_t* row1 = left.data() + 21 * stride;
			const std::uint8_t* row2 = left.data() + 22 * stride;
			const std::uint8_t* row3 = left.data() + 23 * stride;
			const int expected_x = referencePrefilter(row0, row1, row2,
				expected0.data(), expected1.data(), 1, row_width, 31);
			const int actual_x = kernels.prefilter_row_pair(row0, row1, row2, row3,
				actual0.data(), actual1.data(), 1, row_width, 31);
			if(expected_x != actual_x ||
				!compareBytes("prefilter row 0", level, expected0.data(), actual0.data(), row_width) ||
				!compareBytes("prefilter row 1", level, expected1.data(), actual1.data(), row_width))
				return 4;
		}
	}

	std::printf("SIMD kernels agree; hardware maximum=%s selected=%s\n",
		mycv::detail::simdLevelName(maximum), selected.name);
	return 0;
}
