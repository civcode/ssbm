// Kernel A/B: times computeSADvector (SSE) vs computeSADvector_AVX2 (AVX2)
// directly, computing the SAD vector for ALL 1000 keypoints (forward pass
// only, same per-keypoint parameters the matching body derives), and
// sweeping nDisparities over {64, 64+16, ..., 240}.
//
// Both kernels are public static members, so one binary A/Bs them. The
// synthetic pair and keypoints are identical to tests/bench_sad.cpp
// (same seeds), on a 640x480 image.
//
//   ./bench_sad_kernels [iters=20] [sadws=15] [npts=1000] [W=640] [H=480]
//
// NOTE: the _AVX2 kernel is a real AVX2 implementation only when the
// library was built with USE_AVX2=ON (default). With USE_AVX2=OFF it
// forwards to the SSE version and the times will be identical.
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

// deterministic LCG (identical to tests/bench_sad.cpp)
struct Rng
{
	unsigned s;
	explicit Rng(unsigned seed) : s(seed) {}
	unsigned next() { s = s * 1103515245u + 12345u; return s; }
	int range(int lo, int hi) { return lo + (int)((next() >> 16) % (unsigned)(hi - lo + 1)); }
};

// identical synthetic pair to tests/bench_sad.cpp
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

// per-keypoint SAD parameters, exactly as derived in the matching body
struct KP
{
	int mrow, i_start, i_end, i_feat, drange;
};

struct Stats
{
	double best, median, avg; // ms per full 1000-keypoint pass
};

// one "iter" = compute the SAD vector for all keypoints; time ROUNDS rounds
// of `iters` iterations and report best/median/avg of the per-round times.
template <typename F>
static Stats time_fn(int iters, F f)
{
	for (int i = 0; i < iters; i++)
		f(); // warmup

	const int ROUNDS = 9;
	std::vector<double> ms(ROUNDS);
	double sum = 0;
	for (int r = 0; r < ROUNDS; r++)
	{
		auto t0 = Clock::now();
		for (int i = 0; i < iters; i++)
			f();
		auto t1 = Clock::now();
		ms[r] = std::chrono::duration<double, std::milli>(t1 - t0).count() / iters;
		sum += ms[r];
	}
	std::sort(ms.begin(), ms.end());
	return Stats{ ms.front(), ms[ms.size() / 2], sum / ROUNDS };
}

int main(int argc, char** argv)
{
	if (!mycv::cpuHasSSE2() || !mycv::cpuHasAVX2())
	{
		fprintf(stderr, "SKIP: actual SSE2 and AVX2 backends required; use simd_baseline for one available backend.\n");
		return 77;
	}
	const int iters = (argc > 1) ? std::atoi(argv[1]) : 20;
	const int sadws = (argc > 2) ? std::atoi(argv[2]) : 15;
	const int npts = (argc > 3) ? std::atoi(argv[3]) : 1000;
	const int W = (argc > 4) ? std::atoi(argv[4]) : 640;
	const int H = (argc > 5) ? std::atoi(argv[5]) : 480;
	const unsigned seed = 987654321u; // same as bench_sad.cpp

	const int wsh = sadws / 2;

	cv::Mat left, right;
	makePair(W, H, seed, left, right);

	std::vector<cv::KeyPoint> kpts;
	kpts.reserve(npts);
	Rng kptRng(seed ^ 0xA5A5A5A5u);
	for (int i = 0; i < npts; i++)
		kpts.push_back(cv::KeyPoint((float)kptRng.range(wsh + 1, W - 1 - wsh),
		                             (float)kptRng.range(wsh + 1, H - 1 - wsh), 0.0f));

	printf("bench_sad_kernels: size=%dx%d npts=%zu sadws=%d iters=%d avx2_cpu=%d avx2_build=%d | "
	       "ndisp   SSE[ms]   AVX2[ms]  speedup  match\n",
	       W, H, kpts.size(), sadws, iters, mycv::cpuHasAVX2() ? 1 : 0,
#ifdef SSBM_USE_AVX2
	       1
#else
	       0
#endif
	);

	std::vector<KP> kp(npts);
	unsigned sink = 0;
	for (int ndisp = 64; ndisp <= 240; ndisp += 16)
	{
		const int dmax = (ndisp >> 4) << 4; // round to multiple of 16, as in the body

		for (size_t i = 0; i < npts; i++)
		{
			const int x = (int)kpts[i].pt.x;
			int drange = (x - wsh) >> 4 << 4;
			if (drange > dmax)
				drange = dmax;
			kp[i] = KP{ (int)kpts[i].pt.y, x - drange + 1, x, x, drange };
		}

		std::vector<unsigned int>   a32(dmax > 0 ? dmax : 1), b32(dmax > 0 ? dmax : 1);
		std::vector<unsigned short> a16(dmax > 0 ? dmax : 1), b16(dmax > 0 ? dmax : 1);

		// bit-exactness check over all keypoints
		bool ok = true;
		for (const KP& k : kp)
		{
			if (k.drange == 0)
				continue;
			memset(a32.data(), 0, k.drange * sizeof(unsigned int));
			memset(b32.data(), 0, k.drange * sizeof(unsigned int));
			SparseStereoBM::computeSADvector_SSE(left, right, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, a32.data(), a16.data());
			SparseStereoBM::computeSADvector_AVX2(left, right, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, b32.data(), b16.data());
			if (std::memcmp(a32.data(), b32.data(), k.drange * sizeof(unsigned int)) != 0)
			{
				ok = false;
				break;
			}
		}

		// same per-keypoint work as the matching body: zero the u32 buffer,
		// then run the kernel (the kernel zeroes its own sad16 scratch)
		Stats sa = time_fn(iters, [&] {
			for (const KP& k : kp)
			{
				if (k.drange == 0)
					continue;
				memset(a32.data(), 0, k.drange * sizeof(unsigned int));
				SparseStereoBM::computeSADvector_SSE(left, right, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, a32.data(), a16.data());
				sink ^= a32[0];
			}
		});
		Stats sb = time_fn(iters, [&] {
			for (const KP& k : kp)
			{
				if (k.drange == 0)
					continue;
				memset(b32.data(), 0, k.drange * sizeof(unsigned int));
				SparseStereoBM::computeSADvector_AVX2(left, right, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, b32.data(), b16.data());
				sink ^= b32[0];
			}
		});

		printf("ndisp=%4d  %9.3f   %9.3f    %6.2fx   %s%s\n",
		       ndisp, sa.median, sb.median, sa.median / sb.median,
		       ok ? "yes" : "NO!", ok ? "" : "  *** MISMATCH ***");
	}
	// keep the compiler honest (sink is never otherwise read)
	if (sink == 0xDEADBEEFu)
		printf("sink=%u\n", sink);
	return 0;
}
