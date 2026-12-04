#!/usr/bin/env bash
set -euo pipefail
root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
work=$(mktemp -d)
trap 'rmdir "$work" 2>/dev/null || true' EXIT
"${CXX:-c++}" -std=c++14 -O1 -g -Wall -Wextra -Werror -pthread -fsanitize=address,undefined \
    -I"$root/src/include" "$root/tools/tests/ccld_frame_pool_test.cpp" -o "$work/ccld_frame_pool_test"
"$work/ccld_frame_pool_test"
unlink "$work/ccld_frame_pool_test"
printf 'segmented frame claims, growth, pointer lifetime, saturation and concurrent reuse passed\n'
