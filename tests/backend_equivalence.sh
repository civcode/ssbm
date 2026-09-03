#!/bin/sh
# backend_equivalence.sh <test_binary>
#
# Cross-backend bit-exactness check: every SIMD backend that is compiled into
# the library AND supported by this CPU must produce byte-identical output to
# the SSE2 reference in all run modes (base, sub, pre, sub_pre).
#
# A backend is "supported" only if the test binary logs
# "SIMD backend: <name> " (with the exact name) to stderr when run with
# SSBM_SIMD=<name> - this also catches builds where the backend was not
# compiled in (in that case the library logs a fallback warning instead).
#
# Skips (pass) backends the CPU does not support, so the test can run on
# generic x86-64 CI runners as well as AVX2/AVX-512 ones.

bin="$1"
if [ -z "$bin" ] || [ ! -x "$bin" ]; then
    echo "FAIL: usage: backend_equivalence.sh <test_binary>"
    exit 1
fi

tmp="$(mktemp -d)"
trap 'rm -rf "$tmp"' EXIT
fail=0

# run <mode> <backend> [args...] : runs the binary with SSBM_SIMD=<backend>,
# requires the binary to confirm the exact backend on stderr
run() {
    name="$1"; be="$2"; shift 2
    SSBM_SIMD="$be" "$bin" "$@" > "$tmp/$name.$be" 2> "$tmp/$name.$be.err" || return 1
    grep -qF "SIMD backend: $be " "$tmp/$name.$be.err" || return 2
    return 0
}

modes="base sub pre sub_pre"

# 1. SSE2 baseline (all modes)
for m in $modes; do
    case $m in
        base)    set -- "" ;;
        sub)     set -- sub ;;
        pre)     set -- x pre ;;
        sub_pre) set -- sub pre ;;
    esac
    if ! run "$m" sse2 "$@"; then
        echo "FAIL: sse2 baseline mode=$m"
        cat "$tmp/$m.sse2.err"
        exit 1
    fi
done
echo "OK: sse2 baseline captured (4 modes)"

# 2. each wider backend, if the CPU supports it
check() {
    be="$1"; shift
    for f in "$@"; do
        if ! grep -qw "$f" /proc/cpuinfo 2>/dev/null; then
            echo "SKIP: $be (this CPU lacks $f)"
            return 0
        fi
    done
    for m in $modes; do
        case $m in
            base)    set -- "" ;;
            sub)     set -- sub ;;
            pre)     set -- x pre ;;
            sub_pre) set -- sub pre ;;
        esac
        rc=0
        run "$m" "$be" "$@" || rc=$?
        if [ "$rc" -eq 2 ]; then
            echo "FAIL: $be mode=$m - backend not selectable in this build"
            cat "$tmp/$m.$be.err"
            fail=1
        elif [ "$rc" -ne 0 ]; then
            echo "FAIL: $be mode=$m - run error"
            cat "$tmp/$m.$be.err"
            fail=1
        elif cmp -s "$tmp/$m.sse2" "$tmp/$m.$be"; then
            echo "PASS: $be mode=$m identical to sse2"
        else
            echo "FAIL: $be mode=$m differs from sse2"
            diff -u "$tmp/$m.sse2" "$tmp/$m.$be" | head -20
            fail=1
        fi
    done
}

check avx2 avx2
check avx512 avx512f avx512bw avx512cd avx512vl

exit $fail
