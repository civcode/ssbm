#!/bin/sh
# compare.sh <binary> <expected_file> [args...]
# Run <binary> with the given args and diff its stdout against <expected_file>.
bin="$1"; shift
expected="$1"; shift

out=$("$bin" "$@") || { echo "FAIL: $bin $* exited non-zero"; exit 1; }
if [ -z "$out" ]; then
    echo "FAIL: $bin $* produced no output"
    exit 1
fi

if printf '%s\n' "$out" | diff -u "$expected" - > /dev/null 2>&1; then
    echo "PASS: $bin $* matches $(basename "$expected")"
    exit 0
else
    echo "FAIL: $bin $* output differs from $expected"
    printf '%s\n' "$out" | diff -u "$expected" -
    exit 1
fi
