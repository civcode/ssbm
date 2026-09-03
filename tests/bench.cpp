/* SIMD backend benchmark.
 *
 * Builds a deterministic synthetic stereo pair (same generator family as
 * tests/test.cpp, larger scene/keypoint set) and times the full matching
 * pass (prefilter + SAD + consistency + subpixel) per backend, switching
 * backends in-process via ssbm_simd::use_backend().
 *
 * Usage: test_bench [iterations]   (default 5)
 * Prints one line per compiled-in, CPU-supported backend:
 *   <backend> median <ms>  min <ms>
 * With USE_TBB=ON the timing includes the TBB parallel_for, i.e. the real
 * wall time of the whole matching stage.
 */
#include "SparseStereoBM.h"
#include "sparse_sbm/simd_dispatch.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

using tclock = std::chrono::steady_clock;

int main(int argc, char** argv)
{
	const int W = 1024, H = 768;
	const int SADWS = 15;
	const int NDISP = 128;
	const int iters = argc > 1 ? std::atoi(argv[1]) : 5;
	if (iters < 1)
	{
		std::fprintf(stderr, "iterations must be >= 1\n");
		return 2;
	}

	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);

	/* deterministic pseudo-random noise background (identical in both images) */
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();

	/* object in left at x=[400,520), right shifted 45 px left (true disparity 45) */
	for (int y = 60; y < 420; y++)
		for (int x = 400; x < 520; x++)
			left.at<uchar>(y, x) = (uchar)(200 - (x - 400));
	for (int y = 60; y < 420; y++)
		for (int x = 355; x < 475; x++)
			right.at<uchar>(y, x) = (uchar)(200 - (x - 355));

	std::vector<cv::KeyPoint> kpts;
	for (int y = 16; y < H - 16; y += 8)
		for (int x = 16; x < W - 16; x += 8)
			kpts.push_back(cv::KeyPoint((float)x, (float)y, 0.0));

	mycv::SparseStereoBM bm(SADWS, NDISP, true);
	std::vector<float> disp;

	std::printf("bench: %dx%d, %zu keypoints, %d iterations per backend\n", W, H, kpts.size(), iters);
	std::printf("%-8s %14s %14s\n", "backend", "median_ms", "min_ms");

	const ssbm_simd::Backend backends[] =
		{ ssbm_simd::Backend::SSE2, ssbm_simd::Backend::AVX2, ssbm_simd::Backend::AVX512 };
	for (ssbm_simd::Backend b : backends)
	{
		const ssbm_simd::Ops& used = ssbm_simd::use_backend(b);
		if (used.backend != b)
		{
			std::printf("%-8s %14s %14s\n", ssbm_simd::to_string(b), "n/a", "n/a");
			continue;
		}

		bm(left, right, kpts, disp, 1); /* warm-up */

		std::vector<double> ms;
		ms.reserve(iters);
		for (int i = 0; i < iters; i++)
		{
			const auto t0 = tclock::now();
			bm(left, right, kpts, disp, 1);
			const auto t1 = tclock::now();
			ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
		}
		std::sort(ms.begin(), ms.end());
		std::printf("%-8s %14.2f %14.2f\n", ssbm_simd::to_string(b), ms[ms.size() / 2], ms.front());
	}
	return 0;
}
