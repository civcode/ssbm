#!/bin/sh
# Generate independent corrected expectations and compare actual outputs.
# Usage: sh tests/check_corrected_goldens.sh BUILD_DIR out/handoff-NNNN/NAME
# Does not modify tracked golden files.
set -eu
if [ "$#" -ne 2 ]; then
    echo "usage: $0 BUILD_DIR out/handoff-NNNN/NAME" >&2
    exit 2
fi
build=$1
out=$2
case "$out" in out/handoff-*/*) ;; *) echo "use a numbered local output directory" >&2; exit 2;; esac
# Reject traversal to prevent accidental writes outside the ignored directory.
case "$out" in *../*|*/..|*//*|*/./*) echo "invalid output path" >&2; exit 2;; esac
mkdir -p "$out"
if ! git check-ignore -q "$out/placeholder"; then
    echo "output directory is not ignored by Git" >&2; exit 2
fi
failed=0
check() {
    name=$1; shift
    binary=$1; shift
    # Independent oracle and production fixture get their matching mode.
    case "$name" in
        base) "$build/sad31_oracle" stereo > "$out/$name.oracle.txt";;
        sub) "$build/sad31_oracle" stereo sub > "$out/$name.oracle.txt";;
        pre) "$build/sad31_oracle" stereo x pre > "$out/$name.oracle.txt";;
        sub_pre) "$build/sad31_oracle" stereo sub pre > "$out/$name.oracle.txt";;
        sad31) "$build/sad31_oracle" 31 > "$out/$name.oracle.txt";;
        sad31_sub) "$build/sad31_oracle" 31 sub > "$out/$name.oracle.txt";;
        sad17) "$build/sad31_oracle" 17 > "$out/$name.oracle.txt";;
        sad17_sub) "$build/sad31_oracle" 17 sub > "$out/$name.oracle.txt";;
    esac
    if "$build/$binary" "$@" > "$out/$name.actual.txt" &&
       diff -u "$out/$name.oracle.txt" "$out/$name.actual.txt" > "$out/$name.diff"; then
        echo "PASS: $name independent oracle"
    else
        echo "FAIL: $name (see $out/$name.diff)"
        failed=1
    fi
}
check base test_sparse_stereo
check sub test_sparse_stereo sub
check pre test_sparse_stereo x pre
check sub_pre test_sparse_stereo sub pre
check sad31 test_sad31
check sad31_sub test_sad31 31 sub
check sad17 test_sad31 17
check sad17_sub test_sad31 17 sub
exit "$failed"
