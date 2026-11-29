// Kernel-level benchmark: times the SSE and AVX2 variants of the three
// SIMD kernels directly (both are exported static members, so one binary
// can A/B them), and verifies bit-exact output first.
//
//   ./bench_kernels
//
// NOTE: the *_AVX2 functions only differ from the SSE ones when the
// library was built with USE_AVX2=ON (the default). With USE_AVX2=OFF
// they forward to the SSE versions and the times will be identical.

// The kernels are private static members; this test-only file reaches them
// the same way the debug harnesses do. Third-party headers are included
// first so only SparseStereoBM.h is affected.
#include <tbb/tbb.h>
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <vector>
#define private public
#include "SparseStereoBM.h"

using namespace mycv;
using Clock = std::chrono::steady_clock;

struct Stats
{
	double best, median, avg;
};

template <typename F>
static Stats time_fn(int iters, F f)
{
	// warm up (page faults, branch prediction)
	for (int i = 0; i < 100; i++)
		f();

	const int ROUNDS = 9;
	std::vector<double> ns(ROUNDS);
	double sum = 0;
	for (int r = 0; r < ROUNDS; r++)
	{
		auto t0 = Clock::now();
		for (int i = 0; i < iters; i++)
			f();
		auto t1 = Clock::now();
		ns[r] = std::chrono::duration<double, std::nano>(t1 - t0).count() / iters;
		sum += ns[r];
	}
	std::sort(ns.begin(), ns.end());
	return Stats{ ns.front(), ns[ns.size() / 2], sum / ROUNDS };
}

static void print_stats(const char* label, const Stats& a, const Stats& b)
{
	printf("  %-28s SSE %9.1f ns   AVX2 %9.1f ns   speedup %.2fx\n",
		label, a.median, b.median, a.median / b.median);
}

static void bench_sad(const cv::Mat& l, const cv::Mat& r)
{
	const int sad_ws = 15, mrow = 120, i_feat = 200;
	const int dranges[] = { 32, 48, 80, 96, 112, 128, 144, 160, 176, 192, 208, 224, 240 };
	printf("== computeSADvector (mrow=%d, i_feat=%d, sad_ws=%d) ==\n", mrow, i_feat, sad_ws);

	for (size_t d = 0; d < sizeof(dranges) / sizeof(int); d++)
	{
		const int drange = dranges[d];
		int i_start = i_feat - drange + 1;
		if (i_start < sad_ws / 2)
			i_start = sad_ws / 2;	// keep the SAD window inside the image left edge
		const int i_end = i_start + drange - 1;

		std::vector<unsigned int>   s32a(drange), s32b(drange);
		std::vector<unsigned short>  s16a(drange), s16b(drange);

		// correctness first
		SparseStereoBM::computeSADvector_SSE(l, r, mrow, i_start, i_end, i_end, sad_ws, s32a.data(), s16a.data());
		SparseStereoBM::computeSADvector_AVX2(l, r, mrow, i_start, i_end, i_end, sad_ws, s32b.data(), s16b.data());
		const bool ok = std::memcmp(s32a.data(), s32b.data(), drange * sizeof(unsigned int)) == 0 &&
			std::memcmp(s16a.data(), s16b.data(), drange * sizeof(unsigned short)) == 0;

		Stats sa = time_fn(2000, [&] {
			SparseStereoBM::computeSADvector_SSE(l, r, mrow, i_start, i_end, i_end, sad_ws, s32a.data(), s16a.data());
		});
		Stats sb = time_fn(2000, [&] {
			SparseStereoBM::computeSADvector_AVX2(l, r, mrow, i_start, i_end, i_end, sad_ws, s32b.data(), s16b.data());
		});

		char label[64];
		snprintf(label, sizeof(label), "drange=%3d  match=%s", drange, ok ? "yes" : "NO!");
		print_stats(label, sa, sb);
		if (!ok)
			printf("  *** MISMATCH at drange=%d ***\n", drange);
	}
}

static void bench_subpixel(const cv::Mat& l, const cv::Mat& r)
{
	const int mrow = 120, i_feat = 160;
	const unsigned int sad_min0 = 1000;
	const int ipls[] = { 16, 32 };
	printf("== computeSubpixelDisparity (mrow=%d, i_feat=%d, sad_min0=%u) ==\n", mrow, i_feat, sad_min0);

	for (size_t d = 0; d < sizeof(ipls) / sizeof(int); d++)
	{
		const int ipl_ws = ipls[d];
		float da = 0, db = 0;
		std::vector<unsigned short> sa(7 * 8, 0), sb(7 * 8, 0);

		SparseStereoBM::computeSubpixelDisparity_SSE(l, r, mrow, i_feat, ipl_ws, sad_min0, da, sa.data());
		SparseStereoBM::computeSubpixelDisparity_AVX2(l, r, mrow, i_feat, ipl_ws, sad_min0, db, sb.data());
		const bool ok = da == db && std::memcmp(sa.data(), sb.data(), 7 * 8 * sizeof(unsigned short)) == 0;

		Stats sa_t = time_fn(2000, [&] {
			float dv = 0;
			SparseStereoBM::computeSubpixelDisparity_SSE(l, r, mrow, i_feat, ipl_ws, sad_min0, dv, sa.data());
		});
		Stats sb_t = time_fn(2000, [&] {
			float dv = 0;
			SparseStereoBM::computeSubpixelDisparity_AVX2(l, r, mrow, i_feat, ipl_ws, sad_min0, dv, sb.data());
		});

		char label[64];
		snprintf(label, sizeof(label), "ipl_ws=%2d  match=%s", ipl_ws, ok ? "yes" : "NO!");
		print_stats(label, sa_t, sb_t);
		if (!ok)
			printf("  *** MISMATCH at ipl_ws=%d (sse=%.6f avx=%.6f) ***\n", ipl_ws, da, db);
	}
}

static void bench_prefilter(const cv::Mat& src)
{
	printf("== prefilterXSobel (%dx%d, ftzero=31) ==\n", src.cols, src.rows);

	cv::Mat da, db;
	SparseStereoBM::prefilterXSobel_SSE(src, da, 31);
	SparseStereoBM::prefilterXSobel_AVX2(src, db, 31);
	const bool ok = da.size() == db.size() &&
		std::memcmp(da.data, db.data, da.total() * da.elemSize()) == 0;

	Stats sa = time_fn(300, [&] { SparseStereoBM::prefilterXSobel_SSE(src, da, 31); });
	Stats sb = time_fn(300, [&] { SparseStereoBM::prefilterXSobel_AVX2(src, db, 31); });

	char label[64];
	snprintf(label, sizeof(label), "%dx%d full image  match=%s", src.cols, src.rows, ok ? "yes" : "NO!");
	print_stats(label, sa, sb);
	if (!ok)
		printf("  *** MISMATCH ***\n");
}

int main()
{
	if (!mycv::cpuHasSSE2() || !mycv::cpuHasAVX2())
	{
		fprintf(stderr, "SKIP: actual SSE2 and AVX2 backends required; use simd_baseline for one available backend.\n");
		return 77;
	}
	const int W = 640, H = 480;
	cv::Mat left(H, W, CV_8UC1), right(H, W, CV_8UC1);

	// same deterministic synthetic pair as tests/test.cpp
	unsigned seed = 12345;
	for (int y = 0; y < H; y++)
		for (int x = 0; x < W; x++)
		{
			seed = seed * 1103515245u + 12345u;
			left.at<uchar>(y, x) = (uchar)((seed >> 16) & 0xff);
		}
	right = left.clone();
	for (int y = 40; y < 200; y++)
		for (int x = 120; x < 140; x++)
			left.at<uchar>(y, x) = (uchar)(200 - (x - 120));
	for (int y = 40; y < 200; y++)
		for (int x = 105; x < 125; x++)
			right.at<uchar>(y, x) = (uchar)(200 - (x - 105));
	for (int y = 30; y < 40; y++)
		for (int x = 200; x < 212; x++)
			left.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));
	for (int y = 30; y < 40; y++)
		for (int x = 168; x < 180; x++)
			right.at<uchar>(y, x) = (uchar)(60 + ((x * 7 + y * 3) % 195));

	printf("bench_kernels: cpuHasAVX2()=%d, __AVX2__=%d (build with USE_AVX2=OFF makes _AVX2 forward to SSE)\n",
		mycv::cpuHasAVX2() ? 1 : 0,
#if defined(__AVX2__)
		1
#else
		0
#endif
	);
	printf("medians over 9 rounds x N iters, best/median/avg printed as median\n\n");

	bench_sad(left, right);
	printf("\n");
	bench_subpixel(left, right);
	printf("\n");
	bench_prefilter(left);
	return 0;
}
