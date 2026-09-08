// Benchmark: cost of the SAD-vector computation for random keypoints as a
// function of the disparity range.
//
// Scenario: 640x480 synthetic stereo pair, 1000 random keypoints,
// nDisparities swept over {64, 64+16, 64+16*2, ..., 240} (i.e. 64 + 16*k,
// k = 0..10). Subpixel refinement is disabled, so the measured time is
// dominated by the SAD-vector kernels (forward pass, plus the left-right
// consistency-check pass when two nearby local minima are found).
//
// The sequential and parallel variants of the matcher live in separate
// library builds (USE_TBB=OFF: sampleCorrelationSAD_SSE, USE_TBB=ON:
// sampleCorrelationSAD_SSEParallel over TBB parallel_for), so this binary is
// built into each configuration (see CMakeLists.txt) and compared across
// builds:
//
//   ./build_seq/bench_sad     # sequential variant
//   ./build_tbb/bench_sad     # TBB parallel variant
//
// The checksum section is identical across both variants (per-keypoint
// work is independent and the kernels are shared), so it can be diffed to
// verify that the sequential and parallel results agree.
//
// Usage: ./bench_sad [iters=20] [sadws=15] [npts=1000] [W=640] [H=480] [seed]
#include "SparseStereoBM.h"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <vector>

using Clock = std::chrono::steady_clock;

// deterministic LCG (same family as tests/bench_pipeline.cpp)
struct Rng
{
	unsigned s;
	explicit Rng(unsigned seed) : s(seed) {}
	unsigned next() { s = s * 1103515245u + 12345u; return s; }
	int range(int lo, int hi) { return lo + (int)((next() >> 16) % (unsigned)(hi - lo + 1)); }
};

// 640x480 synthetic stereo pair: left is deterministic noise; the right
// image is the left image with a number of blocks shifted horizontally, so
// real disparity structure exists where the blocks moved.
static void makePair(int W, int H, unsigned seed, cv::Mat& left, cv::Mat& right)
{
	left.create(H, W, CV_8UC1);
	Rng rng(seed);
	for (int y = 0; y < H; y++)
	{
		uchar* p = left.ptr<uchar>(y);
		for (int x = 0; x < W; x++)
			p[x] = (uchar)(rng.next() >> 16);
	}
	right = left.clone();

	Rng brng(seed ^ 0x5A5A5A5Au);
	for (int b = 0; b < 40; b++)
	{
		const int bw = brng.range(20, 90);
		const int bh = brng.range(16, 60);
		const int bx = brng.range(0, W - bw);
		const int by = brng.range(0, H - bh);
		const int lo = std::max(-48, -bx);
		const int hi = std::min(48, W - 1 - (bx + bw - 1));
		if (hi < lo)
			continue;
		const int dx = brng.range(lo, hi);
		cv::Mat block = left(cv::Rect(bx, by, bw, bh)).clone();
		block.copyTo(right(cv::Rect(bx + dx, by, bw, bh)));
	}
}

int main(int argc, char** argv)
{
	const int iters = (argc > 1) ? std::atoi(argv[1]) : 20;
	const int sadws = (argc > 2) ? std::atoi(argv[2]) : 15;
	const int npts = (argc > 3) ? std::atoi(argv[3]) : 1000;
	const int W = (argc > 4) ? std::atoi(argv[4]) : 640;
	const int H = (argc > 5) ? std::atoi(argv[5]) : 480;
	const unsigned seed = (argc > 6) ? (unsigned)std::strtoul(argv[6], 0, 10) : 987654321u;

	const int wsh = sadws / 2;

	cv::Mat left, right;
	makePair(W, H, seed, left, right);

	std::vector<cv::KeyPoint> kpts;
	kpts.reserve(npts);
	Rng kptRng(seed ^ 0xA5A5A5A5u);
	for (int i = 0; i < npts; i++)
		// keep points inside the SAD window margin (x > wsh -> drange > 0)
		kpts.push_back(cv::KeyPoint((float)kptRng.range(wsh + 1, W - 1 - wsh),
		                             (float)kptRng.range(wsh + 1, H - 1 - wsh), 0.0f));

	printf("bench_sad: size=%dx%d npts=%zu sadws=%d subpixel=0 prefilter=0 iters=%d avx2=%d tbb=%d seed=%u | "
	       "ndisp  best[ms]  median[ms]  avg[ms]\n",
	       W, H, kpts.size(), sadws, iters, mycv::cpuHasAVX2() ? 1 : 0,
#ifdef HAVE_TBB
	       1
#else
	       0
#endif
	       , seed);

	for (int ndisp = 64; ndisp <= 240; ndisp += 16)
	{
		mycv::SparseStereoBM bm(sadws, ndisp, /*subPixelDisparity=*/false);
		std::vector<float> disp;

		bm(left, right, kpts, disp, 0); // warmup (allocations / page faults)

		std::vector<double> ms;
		ms.reserve(iters);
		for (int i = 0; i < iters; i++)
		{
			auto t0 = Clock::now();
			bm(left, right, kpts, disp, 0);
			auto t1 = Clock::now();
			ms.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
		}
		std::sort(ms.begin(), ms.end());
		double sum = 0.0;
		for (double v : ms)
			sum += v;

		int valid = 0;
		double dispsum = 0.0;
		for (float d : disp)
			if (d < FLT_MAX) { valid++; dispsum += d; }

		printf("ndisp=%4d  %8.3f   %8.3f   %8.3f   (valid=%d)\n",
		       ndisp, ms.front(), ms[ms.size() / 2], sum / iters, valid);

		printf("checksum ndisp=%d valid=%d sum=%.6f\n", ndisp, valid, dispsum);
	}
	return 0;
}
