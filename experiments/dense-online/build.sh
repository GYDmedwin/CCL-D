#!/usr/bin/env bash
set -euo pipefail
here=$(cd "$(dirname "$0")" && pwd)
top=$(cd "$here/../.." && pwd)
rccl=${RCCL_SOURCE:-$top}
out=${1:?pass an output directory}
mkdir -p "$out"
out=$(cd "$out" && pwd)
test -f "$rccl/src/include/ccld_cadence.hpp"
flags=(-std=c++17 -O2 -pthread -I"$top/backends" -I"$rccl/src/include")
"${CXX:-c++}" "${flags[@]}" -shared -fPIC "$here/publisher.cc" -o "$out/publisher.so"
for test in "$here"/tests/test_*.cc; do
    exe="$out/$(basename "$test" .cc)"
    "${CXX:-c++}" "${flags[@]}" "$test" -o "$exe"
    "$exe"
done
make -C "$top/backends/handoff" test OUT="$out"
if [[ ${HOST_TESTS_ONLY:-0} != 1 ]]; then
    make -C "$top/backends/handoff" hip-production OUT="$out" DTK_HOME="${DTK_HOME:-${ROCM_PATH:?}}"
fi
