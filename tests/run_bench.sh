#!/bin/sh
# One-command SSE vs AVX2 benchmark suite for the sparse stereo BM kernels.
#
# Builds all four library configurations, runs the kernel-level A/B
# (bench_kernels) and the end-to-end A/B (bench_pipeline) across image
# sizes, then re-runs the regression tests:
#
#   build_seq       : sequential, AVX2 (USE_AVX2=ON)
#   build_seq_sse   : sequential, SSE only (USE_AVX2=OFF)
#   build_tbb       : TBB parallel, AVX2 (USE_TBB=ON)
#   build_tbb_sse   : TBB parallel, SSE only (USE_TBB=ON USE_AVX2=OFF)
#
# Usage: tests/run_bench.sh
set -e
cd "$(dirname "$0")/.."

JOBS=$(getconf _NPROCESSORS_ONLN 2>/dev/null || echo 4)

# --- build all four configurations -----------------------------------------
build_cfg()
{
	dir=$1; shift
	printf 'Building %-15s %s\n' "$dir" "$*"
	cmake -S . -B "$dir" -DCMAKE_BUILD_TYPE=Release "$@" > /dev/null
	cmake --build "$dir" -j "$JOBS" > /dev/null
}

build_cfg build_seq
build_cfg build_seq_sse -DUSE_AVX2=OFF
build_cfg build_tbb     -DUSE_TBB=ON
build_cfg build_tbb_sse -DUSE_TBB=ON -DUSE_AVX2=OFF

run_mode()
{
	dir=$1; iters=$2; shift 2
	for mode in '"" ""' '"sub" ""' '"x" "pre"' '"sub" "pre"'; do
		eval ./"$dir"/bench_pipeline $mode "$iters" "$@"
	done
}

# --- kernel-level A/B (needs the AVX2 build) ---------------------------------
echo
echo "==============================================================================="
echo " 1. KERNEL A/B  (build_seq; medians, both variants in one binary)"
echo "============================================================================="
./build_seq/bench_kernels

# --- end-to-end A/B at three image sizes --------------------------------------
for spec in "320 240 300" "640 480 150" "1280 960 50"; do
	set -- $spec
	echo
	echo "==============================================================================="
	echo " 2. PIPELINE A/B  ${1}x${2}, ${3} iters, 4 modes x 4 builds (medians, ms/run)"
	echo "============================================================================="
	for dir in build_seq build_seq_sse build_tbb build_tbb_sse; do
		run_mode "$dir" "$3" "$1" "$2"
	done
done

# --- regression check ----------------------------------------------------------
echo
echo "==============================================================================="
echo " 3. REGRESSION  (expected-output diffs in all four builds)"
echo "============================================================================="
for dir in build_seq build_seq_sse build_tbb build_tbb_sse; do
	(cd "$dir" && ctest 2>&1 | grep -E "tests passed|tests failed") | sed "s/^/  $dir: /"
done
