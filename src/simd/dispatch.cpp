/* Runtime SIMD backend selection: SSBM_SIMD env override > build-time force
 * > CPUID auto-detection. See include/sparse_sbm/simd_dispatch.h. */
#include "sparse_sbm/simd_dispatch.h"
#include "simd_kernels.h"

#include <cstdlib>
#include <cstring>
#include <iostream>

namespace ssbm_simd
{

	const char* to_string(Backend b)
	{
		switch (b)
		{
		case Backend::SSE2:   return "sse2";
		case Backend::AVX2:   return "avx2";
		case Backend::AVX512: return "avx512";
		}
		return "?";
	}

	namespace {

	int rank(Backend b)
	{
		switch (b)
		{
		case Backend::SSE2:   return 0;
		case Backend::AVX2:   return 1;
		case Backend::AVX512: return 2;
		}
		return 0;
	}

	const Ops* table_for(Backend b)
	{
		switch (b)
		{
		case Backend::SSE2:
			return &ops_sse2;
#ifdef SSBM_HAVE_AVX2
		case Backend::AVX2:
			return &ops_avx2;
#endif
#ifdef SSBM_HAVE_AVX512
		case Backend::AVX512:
			return &ops_avx512;
#endif
		}
		return nullptr;
	}

	bool parse_name(const char* s, Backend* out)
	{
		if (!std::strcmp(s, "sse2"))   { *out = Backend::SSE2;   return true; }
		if (!std::strcmp(s, "avx2"))   { *out = Backend::AVX2;   return true; }
		if (!std::strcmp(s, "avx512")) { *out = Backend::AVX512; return true; }
		return false;
	}

	/* process-wide explicit override set by use_backend() (test/diagnostic
	 * hook). Written single-threaded before work is dispatched; read from
	 * the (parallel) hot path afterwards. */
	const Ops* g_override = nullptr;

	const Ops* select_backend()
	{
		/* 1. environment override */
		const char* env = std::getenv("SSBM_SIMD");
		if (env && env[0] && std::strcmp(env, "auto") != 0)
		{
			Backend want;
			if (parse_name(env, &want))
			{
				const Ops* t = table_for(want);
				if (t && rank(detect()) >= rank(want))
				{
					std::cerr << "[ssbm] SIMD backend: " << to_string(want) << " (SSBM_SIMD)\n";
					return t;
				}
				std::cerr << "[ssbm] SSBM_SIMD=" << env
					<< " not usable in this build/CPU; falling back to auto-detect\n";
			}
			else
			{
				std::cerr << "[ssbm] invalid SSBM_SIMD=" << env
					<< " (expected sse2|avx2|avx512|auto); falling back to auto-detect\n";
			}
		}

		/* 2. build-time forced backend */
#ifdef SSBM_FORCE_SIMD_SSE2
		{
			std::cerr << "[ssbm] SIMD backend: sse2 (forced at build time)\n";
			return &ops_sse2;
		}
#endif
#ifdef SSBM_FORCE_SIMD_AVX512
		if (table_for(Backend::AVX512))
		{
			std::cerr << "[ssbm] SIMD backend: avx512 (forced at build time)\n";
			return table_for(Backend::AVX512);
		}
		std::cerr << "[ssbm] SSBM_FORCE_SIMD=avx512 but avx512 backend not compiled in; auto-detecting\n";
#endif
#ifdef SSBM_FORCE_SIMD_AVX2
		if (table_for(Backend::AVX2))
		{
			std::cerr << "[ssbm] SIMD backend: avx2 (forced at build time)\n";
			return table_for(Backend::AVX2);
		}
		std::cerr << "[ssbm] SSBM_FORCE_SIMD=avx2 but avx2 backend not compiled in; auto-detecting\n";
#endif

		/* 3. runtime detection (step down if the detected backend was not
		 * compiled into this binary) */
		Backend d = detect();
		const Ops* t = table_for(d);
		if (!t)
			t = table_for(Backend::AVX2) ? table_for(Backend::AVX2) : table_for(Backend::SSE2);
		std::cerr << "[ssbm] SIMD backend: " << to_string(t->backend) << " (auto-detected)\n";
		return t;
	}

	} // namespace

	Backend detect()
	{
#ifdef _MSC_VER
		int r[4] = {0, 0, 0, 0};
		__cpuidex(r, 7, 0);
		const bool avx2 = (r[1] & (1u << 5)) != 0;
		const bool avx512f  = (r[1] & (1u << 16)) != 0;
		const bool avx512cd = (r[1] & (1u << 6)) != 0;
		const bool avx512bw = (r[1] & (1u << 30)) != 0;
		const bool avx512vl = (r[1] & (1u << 31)) != 0;
		if (avx512f && avx512cd && avx512bw && avx512vl)
			return Backend::AVX512;
		if (avx2)
			return Backend::AVX2;
		return Backend::SSE2;
#else
		if (__builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512cd") &&
			__builtin_cpu_supports("avx512bw") && __builtin_cpu_supports("avx512vl"))
			return Backend::AVX512;
		if (__builtin_cpu_supports("avx2"))
			return Backend::AVX2;
		return Backend::SSE2;
#endif
	}

	const Ops& ops()
	{
		if (g_override)
			return *g_override;
		static const Ops* p = select_backend();
		return *p;
	}

	const Ops& use_backend(Backend b)
	{
		const Ops* t = table_for(b);
		if (!t)
		{
			std::cerr << "[ssbm] use_backend(" << to_string(b)
				<< "): not compiled into this build; keeping "
				<< to_string(ops().backend) << "\n";
			return ops();
		}
		if (rank(detect()) < rank(b))
		{
			std::cerr << "[ssbm] use_backend(" << to_string(b)
				<< "): CPU lacks the required features; keeping "
				<< to_string(ops().backend) << "\n";
			return ops();
		}
		g_override = t;
		std::cerr << "[ssbm] SIMD backend: " << to_string(b) << " (use_backend)\n";
		return *t;
	}

} // namespace ssbm_simd
