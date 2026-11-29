// AVX-512 kernel benchmark: times the SSE, AVX2 and AVX-512 variants of the
// three SIMD kernels (computeSADvector, computeSubpixelDisparity,
// prefilterXSobel) and of the full sampleCorrelationSAD matcher directly, and
// verifies bit-exact output first.
//
// All variants are public members of mycv::SparseStereoBM, so one binary
// A/Bs them:
//
//   ./bench_avx512 [iters=20] [sadws=15] [npts=1000] [W=640] [H=480]
//
// The synthetic stereo pair and the 1000 random keypoints are identical to
// tests/bench_sad.cpp (same seeds), on a 640x480 image.
//
// What is measured (per section, medians of 9 rounds x iters):
//   1. computeSADvector         SSE vs AVX2 vs AVX512, all 1000 keypoints,
//                               nDisparities swept 64..240 (forward pass).
//   2. computeSubpixelDisparity SSE vs AVX2 vs AVX512, all 1000 keypoints,
//                               ipl_ws=32 (clamped per keypoint); ndisp-
//                               independent so measured once.
//   3. prefilterXSobel          SSE vs AVX2 vs AVX512, one full image per
//                               size in the 320x240 / 640x480 / 1280x960 /
//                               2560x1920 size sweep, plus the default 640x480
//                               warmup case.
//   4. sampleCorrelationSAD     SSE vs AVX512 (full matcher), all 1000
//                               keypoints, subpixel on/off, ndisp 64..240.
//                               On an AVX2+AVX512 CPU the SSE matcher already
//                               uses the AVX2 SAD kernel and the AVX512
//                               subpixel kernel, so this isolates the gain
//                               from the AVX512 SAD kernel end-to-end.
//
// NOTE: the _AVX512 entry points are real AVX-512 code only when the library
// was built with USE_AVX512=ON (the default). With USE_AVX512=OFF they forward
// to the AVX2 implementations and the AVX512 column will be identical to
// AVX2 (1.00x) -- a useful sanity check (the header prints avx512_build).
#include <opencv2/opencv.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/highgui.hpp>
#include <opencv2/calib3d.hpp>
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

#include "SparseStereoBM.h"

using namespace mycv;
using Clock = std::chrono::steady_clock;

// Runtime selection for the "AVX512" column: on AVX-512 CPUs these are the
// real AVX-512 entry points; otherwise they forward to the AVX2
// implementations (or the SSE implementations on CPUs without AVX2) -
// exactly what a USE_AVX512=OFF library does. Calling the _AVX512 kernels
// directly on a CPU without AVX-512 is a SIGILL, so this forwarding also
// keeps the benchmark runnable on such hardware. The bit-exact checks stay
// valid (the fallbacks are bit-identical); the AVX512 timings on a
// non-AVX-512 CPU are forwarded-implementation timings, not AVX-512 timings.
using SadFn   = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, int, int, unsigned int*, unsigned short*);
using SubpxFn = void (*)(const cv::Mat&, const cv::Mat&, int, int, int, const unsigned int, float&, unsigned short*);
using PrefFn  = void (*)(const cv::Mat&, cv::Mat&, int);
static const SadFn sad_fn =
    cpuHasAVX512() ? &SparseStereoBM::computeSADvector_AVX512
                   : cpuHasAVX2() ? &SparseStereoBM::computeSADvector_AVX2
                                  : &SparseStereoBM::computeSADvector;
static const SubpxFn subpx_fn =
    cpuHasAVX512() ? &SparseStereoBM::computeSubpixelDisparity_AVX512
                   : cpuHasAVX2() ? &SparseStereoBM::computeSubpixelDisparity_AVX2
                                  : &SparseStereoBM::computeSubpixelDisparity;
static const PrefFn pref_fn =
    cpuHasAVX512() ? &SparseStereoBM::prefilterXSobel_AVX512
                   : cpuHasAVX2() ? &SparseStereoBM::prefilterXSobel_AVX2
                                  : &SparseStereoBM::prefilterXSobel;

// deterministic LCG (identical to tests/bench_sad.cpp)
struct Rng
{
	unsigned s;
	explicit Rng(unsigned seed) : s(seed) {}
	unsigned next() { s = s * 1103515245u + 12345u; return s; }
	int range(int lo, int hi) { return lo + (int)((next() >> 16) % (unsigned)(hi - lo + 1)); }
};

// identical synthetic pair to tests/bench_sad.cpp: deterministic noise on the
// left, then 40 randomly-shifted blocks on the right so real disparity
// structure exists.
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

static cv::Mat makeGreyscale(int W, int H, unsigned seed)
{
	cv::Mat img(H, W, CV_8UC1);
	Rng rng(seed);
	for (int y = 0; y < H; y++)
	{
		uchar* p = img.ptr<uchar>(y);
		for (int x = 0; x < W; x++)
			p[x] = (uchar)(rng.next() >> 16);
	}
	return img;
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

// one "iter" = compute the target over all keypoints / the whole image; time
// ROUNDS rounds of `iters` iterations and report best/median/avg of the
// per-round times (ms/iter).
template <typename F>
static Stats time_fn(int iters, F f)
{
	for (int i = 0; i < iters; i++)
		f(); // warmup (allocations / page faults)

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

// ----------------------------------------------------------------------------
// 1. computeSADvector: SSE vs AVX2 vs AVX512 over all 1000 keypoints.
//    Same per-keypoint work as the matching body: zero the u32 buffer, then
//    run the kernel (the kernel zeroes its own u16 scratch).
// ----------------------------------------------------------------------------
static void bench_sad(int iters, int sadws, int W, int H,
                      const cv::Mat& l, const cv::Mat& r,
                      const std::vector<cv::KeyPoint>& kpts,
                      std::vector<KP>& kp, double& worst_ms, int& worst_ms_ndisp,
                      double& best_speedup, double& worst_speedup, int& worst_speedup_ndisp)
{
	const int wsh = sadws / 2;
	printf("== computeSADvector  (mrow/col per keypoint, sad_ws=%d) ==\n", sadws);
	printf("ndisp   SSE[ms]   AVX2[ms]  AVX512[ms]  speedupA2  speedup512  throughput512[Mpix-pair/s]  match\n");

	worst_ms = 0; best_speedup = 0; worst_speedup = 1e9;

	for (int ndisp = 64; ndisp <= 240; ndisp += 16)
	{
		const int dmax = (ndisp >> 4) << 4; // round to multiple of 16, as in the body

		for (size_t i = 0; i < kp.size(); i++)
		{
			const int x = (int)kpts[i].pt.x;
			int drange = (x - wsh) >> 4 << 4;
			if (drange > dmax)
				drange = dmax;
			kp[i] = KP{ (int)kpts[i].pt.y, x - drange + 1, x, x, drange };
		}

		std::vector<unsigned int>   s32(dmax > 0 ? dmax : 1);
		std::vector<unsigned short> s16(dmax > 0 ? dmax : 1);

		// bit-exactness: SSE vs AVX2 vs AVX512 over all keypoints
		std::vector<unsigned int>   ref(dmax > 0 ? dmax : 1);
		std::vector<unsigned short> ref16(dmax > 0 ? dmax : 1);
		std::vector<unsigned int> avx2_result(dmax > 0 ? dmax : 1);
		bool ok = true;
		for (const KP& k : kp)
		{
			if (k.drange == 0)
				continue;
			memset(ref.data(), 0, k.drange * sizeof(unsigned int));
			SparseStereoBM::computeSADvector_SSE(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, ref.data(), ref16.data());
			unsigned int* a2 = avx2_result.data(); unsigned short* b2 = s16.data();
			memset(a2, 0, k.drange * sizeof(unsigned int));
			SparseStereoBM::computeSADvector_AVX2(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, a2, b2);
			unsigned int* a5 = s32.data(); unsigned short* b5 = s16.data();
			memset(a5, 0, k.drange * sizeof(unsigned int));
			sad_fn(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, a5, b5);
			if (std::memcmp(ref.data(), a2, k.drange * sizeof(unsigned int)) != 0 ||
			    std::memcmp(ref.data(), a5, k.drange * sizeof(unsigned int)) != 0)
			{ ok = false; break; }
		}

		// total window-pixel work for the pass (drange disparities x sadws^2 diffs)
		double work = 0;
		for (const KP& k : kp)
			work += (double)k.drange * sadws * sadws;

		Stats sa = time_fn(iters, [&] {
			for (const KP& k : kp)
			{
				if (k.drange == 0)
					continue;
				memset(s32.data(), 0, k.drange * sizeof(unsigned int));
				SparseStereoBM::computeSADvector_SSE(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, s32.data(), s16.data());
			}
		});
		Stats sb = time_fn(iters, [&] {
			for (const KP& k : kp)
			{
				if (k.drange == 0)
					continue;
				memset(s32.data(), 0, k.drange * sizeof(unsigned int));
				SparseStereoBM::computeSADvector_AVX2(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, s32.data(), s16.data());
			}
		});
		Stats sc = time_fn(iters, [&] {
			for (const KP& k : kp)
			{
				if (k.drange == 0)
					continue;
				memset(s32.data(), 0, k.drange * sizeof(unsigned int));
				sad_fn(l, r, k.mrow, k.i_start, k.i_end, k.i_feat, sadws, s32.data(), s16.data());
			}
		});

		const double sp2 = sa.median / sb.median;
		const double sp5 = sa.median / sc.median;
		const double thr = (sc.median > 0.0) ? work / (sc.median * 1e3) : 0.0; // M pixel-pair / second

		printf("ndisp=%4d  %9.3f   %9.3f   %9.3f     %7.2fx     %7.2fx     %11.1f        %s%s\n",
		       ndisp, sa.median, sb.median, sc.median, sp2, sp5, thr,
		       ok ? "yes" : "NO!", ok ? "" : "  *** MISMATCH ***");

		if (sc.median > worst_ms) { worst_ms = sc.median; worst_ms_ndisp = ndisp; }
		if (sp5 > best_speedup) best_speedup = sp5;
		if (sp5 < worst_speedup) { worst_speedup = sp5; worst_speedup_ndisp = ndisp; }
	}
}

// ----------------------------------------------------------------------------
// 2. computeSubpixelDisparity: SSE vs AVX2 vs AVX512 over all 1000 keypoints.
//    ipl_ws=32 is passed to every call (the kernel clamps it per keypoint,
//    exactly as the matcher does). dispval is derived per keypoint from the
//    forward SAD + findLocalMinima, i.e. the value the matcher feeds in. The
//    subpixel cost is independent of nDisparities, so it is measured once.
// ----------------------------------------------------------------------------
static void bench_subpixel(int iters, int sadws,
                           const cv::Mat& l, const cv::Mat& r,
                           const std::vector<cv::KeyPoint>& kpts,
                           int ndisp)
{
	const int wsh = sadws / 2;
	const int dmax = (ndisp >> 4) << 4;
	const int ipl_ws = SUB_PIXEL_DISPARITY_WINDOW_SIZE; // 32

	// per-keypoint initial dispval, exactly as the matcher derives it
	std::vector<float> dv0(kpts.size());
	std::vector<unsigned int> s32(dmax > 0 ? dmax : 1);
	std::vector<unsigned short> s16(dmax > 0 ? dmax : 1);
	std::vector<unsigned short> sub(7 * 8);
	for (size_t i = 0; i < kpts.size(); i++)
	{
		const int x = (int)kpts[i].pt.x;
		int drange = (x - wsh) >> 4 << 4;
		if (drange > dmax)
			drange = dmax;
		if (drange < 0)
			drange = 0;
		const int i_start = x - drange + 1;
		if (drange > 0)
		{
			memset(s32.data(), 0, drange * sizeof(unsigned int));
			SparseStereoBM::computeSADvector_SSE(l, r, (int)kpts[i].pt.y, i_start, x, x, sadws, s32.data(), s16.data());
			int sad_min0, sad_min1, idx0, idx1;
			SparseStereoBM::findLocalMinima<unsigned int>(s32.data(), drange, &sad_min0, &sad_min1, &idx0, &idx1);
			dv0[i] = idx0 < 0 ? 0.0f : static_cast<float>(drange - idx0 - 1);
		}
		else
		{
			dv0[i] = 0.0f;
		}
	}

	printf("== computeSubpixelDisparity  (ipl_ws=%d, dispval from ndisp=%d forward SAD) ==\n",
	       ipl_ws, ndisp);

	// bit-exactness: dispval across the three variants, per keypoint
	std::vector<float> dref(kpts.size()), da(kpts.size()), db(kpts.size());
	std::vector<unsigned short> sref(7 * 8), sa(7 * 8), sb(7 * 8);
	bool ok = true;
	for (size_t i = 0; i < kpts.size(); i++)
	{
		SparseStereoBM::computeSubpixelDisparity_SSE(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, dref[i] = dv0[i], sref.data());
		SparseStereoBM::computeSubpixelDisparity_AVX2(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, da[i] = dv0[i], sa.data());
		subpx_fn(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, db[i] = dv0[i], sb.data());
		if (dref[i] != da[i] || dref[i] != db[i] ||
		    std::memcmp(sref.data(), sa.data(), 7 * 8 * sizeof(unsigned short)) != 0 ||
		    std::memcmp(sref.data(), sb.data(), 7 * 8 * sizeof(unsigned short)) != 0)
		{ ok = false; break; }
	}

	unsigned sink = 0;
	Stats sa_t = time_fn(iters, [&] {
		for (size_t i = 0; i < kpts.size(); i++)
		{
			float dv = dv0[i];
			SparseStereoBM::computeSubpixelDisparity_SSE(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, dv, sub.data());
			sink ^= (unsigned)(dv * 1e3f);
		}
	});
	Stats sb_t = time_fn(iters, [&] {
		for (size_t i = 0; i < kpts.size(); i++)
		{
			float dv = dv0[i];
			SparseStereoBM::computeSubpixelDisparity_AVX2(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, dv, sub.data());
			sink ^= (unsigned)(dv * 1e3f);
		}
	});
	Stats sc_t = time_fn(iters, [&] {
		for (size_t i = 0; i < kpts.size(); i++)
		{
			float dv = dv0[i];
			subpx_fn(l, r, (int)kpts[i].pt.y, (int)kpts[i].pt.x, ipl_ws, 1000u, dv, sub.data());
			sink ^= (unsigned)(dv * 1e3f);
		}
	});

	printf("  %-44s SSE %9.3f ms   AVX2 %9.3f ms   AVX512 %9.3f ms   speedup512 %6.2fx   match %s%s\n",
	       "1000 keypoints, one full pass", sa_t.median, sb_t.median, sc_t.median,
	       sa_t.median / sc_t.median, ok ? "yes" : "NO!", ok ? "" : "  *** MISMATCH ***");
	if (sink == 0xDEADBEEFu)
		printf("sink=%u\n", sink); // keep the compiler honest
}

// ----------------------------------------------------------------------------
// 3. prefilterXSobel: SSE vs AVX2 vs AVX512, one full image.
// ----------------------------------------------------------------------------
static void bench_prefilter(int iters, const cv::Mat& src)
{
	const int ftzero = 31; // value used by the matcher (operator())
	cv::Mat da, db, dc;
	SparseStereoBM::prefilterXSobel_SSE(src, da, ftzero);
	SparseStereoBM::prefilterXSobel_AVX2(src, db, ftzero);
	pref_fn(src, dc, ftzero);
	const bool ok = da.size() == db.size() && da.size() == dc.size() &&
		std::memcmp(da.data, db.data, da.total() * da.elemSize()) == 0 &&
		std::memcmp(da.data, dc.data, da.total() * da.elemSize()) == 0;

	// dst already has the right size/type, so dst.create() inside the kernel
	// is a no-op after the first call (we time the filter, not the alloc).
	Stats sa = time_fn(iters, [&] { SparseStereoBM::prefilterXSobel_SSE(src, da, ftzero); });
	Stats sb = time_fn(iters, [&] { SparseStereoBM::prefilterXSobel_AVX2(src, db, ftzero); });
	Stats sc = time_fn(iters, [&] { pref_fn(src, dc, ftzero); });

	printf("== prefilterXSobel  (%dx%d, ftzero=%d) ==\n", src.cols, src.rows, ftzero);
	printf("  %-44s SSE %9.3f ms   AVX2 %9.3f ms   AVX512 %9.3f ms   speedup512 %6.2fx   match %s%s\n",
	       "one full image", sa.median, sb.median, sc.median,
	       sa.median / sc.median, ok ? "yes" : "NO!", ok ? "" : "  *** MISMATCH ***");
}

// ----------------------------------------------------------------------------
// 4. sampleCorrelationSAD: full matcher, SSE vs AVX512, all 1000 keypoints.
// The public sampleCorrelationSAD() entry point auto-dispatches to the
// AVX512 kernels on AVX512 CPUs, so the benchmark temporarily overrides the
// runtime CPUID checks to force the real SSE and AVX512 paths for a fair
// comparison in one binary.
// ----------------------------------------------------------------------------
static void bench_pipeline(int iters, int sadws,
                           const cv::Mat& l, const cv::Mat& r,
                           const std::vector<cv::KeyPoint>& kpts)
{
	printf("== sampleCorrelationSAD  (full matcher, all keypoints) ==\n");
	printf("note: force-dispatching the runtime AVX2/AVX512 checks to compare the real SSE vs AVX512 matcher back-ends in one binary\n");
	printf("%-6s %-6s %-10s %-12s %-8s %-7s %s\n",
	       "ndisp", "subpx", "SSE[ms]", "AVX512[ms]", "speedup", "valid", "bit-exact(disp)");

	for (int ndisp = 64; ndisp <= 240; ndisp += 16)
	{
		for (int sub = 0; sub <= 1; sub++)
		{
			SparseStereoBM bm_sse(sadws, ndisp, sub != 0);
			SparseStereoBM bm_avx(sadws, ndisp, sub != 0);
			std::vector<float> d_sse, d_avx;

			{
				setenv("SSBM_FORCE_AVX2", "0", 1);
				setenv("SSBM_FORCE_AVX512", "0", 1);
				bm_sse.sampleCorrelationSAD(l, r, kpts, d_sse, sadws, sub != 0);
			}
			{
				setenv("SSBM_FORCE_AVX2", "1", 1);
				setenv("SSBM_FORCE_AVX512", "1", 1);
				bm_avx.sampleCorrelationSAD_AVX512(l, r, kpts, d_avx, sadws, sub != 0);
			}

			bool ok = d_sse.size() == d_avx.size();
			if (ok)
			{
				for (size_t i = 0; i < d_sse.size(); i++)
					if (d_sse[i] != d_avx[i]) { ok = false; break; }
			}

			Stats sa = time_fn(iters, [&] {
				setenv("SSBM_FORCE_AVX2", "0", 1);
				setenv("SSBM_FORCE_AVX512", "0", 1);
				bm_sse.sampleCorrelationSAD(l, r, kpts, d_sse, sadws, sub != 0);
			});
			Stats sc = time_fn(iters, [&] {
				setenv("SSBM_FORCE_AVX2", "1", 1);
				setenv("SSBM_FORCE_AVX512", "1", 1);
				bm_avx.sampleCorrelationSAD_AVX512(l, r, kpts, d_avx, sadws, sub != 0);
			});

			// restore the default runtime detection for the rest of the binary
			unsetenv("SSBM_FORCE_AVX2");
			unsetenv("SSBM_FORCE_AVX512");

			int valid = 0;
			for (float d : d_avx)
				if (d < FLT_MAX) { valid++; }

			printf("%-6d %-6d %9.3f %12.3f %8.2fx %7d %s%s\n",
			       ndisp, sub, sa.median, sc.median, sa.median / sc.median, valid,
			       ok ? "yes" : "NO!", ok ? "" : "  *** MISMATCH ***");
		}
	}
}

// ----------------------------------------------------------------------------
int main(int argc, char** argv)
{
	const int iters = (argc > 1) ? std::atoi(argv[1]) : 20;
	const int sadws = (argc > 2) ? std::atoi(argv[2]) : 15;
	const int npts  = (argc > 3) ? std::atoi(argv[3]) : 1000;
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

	printf("bench_avx512: size=%dx%d npts=%zu sadws=%d iters=%d avx2_cpu=%d avx512_cpu=%d avx512_build=%d | "
	       "medians over 9 rounds x %d iters\n",
	       W, H, kpts.size(), sadws, iters, mycv::cpuHasAVX2() ? 1 : 0, mycv::cpuHasAVX512() ? 1 : 0,
#ifdef SSBM_USE_AVX512
	       1
#else
	       0
#endif
	       , iters);
	printf("\n");

	if (!cpuHasSSE2() || !cpuHasAVX2() || !cpuHasAVX512())
	{
		fprintf(stderr, "SKIP: benchmark requires actual SSE2, AVX2 and AVX-512 backends; use simd_baseline for one available backend.\n");
		return 77;
	}

	std::vector<KP> kp(npts);
	double worst_sad_ms = 0, best_sp512 = 0, worst_sp512 = 1e9;
	int worst_sad_ndisp = 0, worst_sp_ndisp = 0;

	bench_sad(iters, sadws, W, H, left, right, kpts, kp, worst_sad_ms, worst_sad_ndisp, best_sp512, worst_sp512, worst_sp_ndisp);
	printf("\n");
	bench_subpixel(iters, sadws, left, right, kpts, /*ndisp=*/120);
	printf("\n");
	bench_prefilter(iters, left);
	printf("\n");

	printf("== prefilterXSobel size sweep (SSE vs AVX2 vs AVX512) ==\n");
	const std::vector<cv::Size> prefilter_sizes = {
		cv::Size(320, 240),
		cv::Size(640, 480),
		cv::Size(1280, 960),
		cv::Size(2560, 1920)
	};
	for (const cv::Size& sz : prefilter_sizes)
	{
		if (sz.width == W && sz.height == H)
			continue;
		cv::Mat src = makeGreyscale(sz.width, sz.height, (unsigned)(0x9E3779B9u ^ (sz.width << 16) ^ sz.height));
		bench_prefilter(iters, src);
		printf("\n");
	}
	bench_pipeline(iters, sadws, left, right, kpts);

	// quick evaluation summary (the SAD kernel is the dominant, data-parallel
	// work, so it sets the ceiling for the whole matcher)
	printf("\n");
	printf("SUMMARY -- AVX-512 vs SSE, computeSADvector over 1000 keypoints (640x480):\n");
	printf("  slowest 1000-keypoint SAD pass (AVX512): %.3f ms  (ndisp=%d)\n", worst_sad_ms, worst_sad_ndisp);
	printf("  speedup over SSE: %.2fx (ndisp=%d) .. %.2fx (best)\n", worst_sp512, worst_sp_ndisp, best_sp512);
	printf("  => the AVX-512 SAD kernel is the main end-to-end win; see section 4 for the\n");
	printf("     full sampleCorrelationSAD matcher (SSE vs AVX512) at each ndisp/subpixel.\n");
	return 0;
}
