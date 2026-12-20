#!/usr/bin/env bash
# Run inside the target DTK training image. No system install or library replacement.
set -euo pipefail
root="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$root"
export ROCM_PATH="${ROCM_PATH:-/opt/dtk}"
export HIP_PATH="${HIP_PATH:-$ROCM_PATH/hip}"
export PATH="$ROCM_PATH/bin:$ROCM_PATH/llvm/bin:$PATH"
export CMAKE_PREFIX_PATH="${HYHAL_HOME:-/opt/hyhal}:$ROCM_PATH:$HIP_PATH:$ROCM_PATH/llvm${CMAKE_PREFIX_PATH:+:$CMAKE_PREFIX_PATH}"
arch="${GPU_TARGETS:-gfx936}"
directory="${CCLD_BUILD_DIR:-$root/build-ccld-$arch}"
case "$directory" in /*) ;; *) directory="$root/$directory";; esac
host_input="${CCLD_HOST_INPUT:-OFF}"
case "$host_input" in ON|OFF) ;; *) echo "CCLD_HOST_INPUT must be ON or OFF" >&2; exit 2;; esac
codegen="${CCLD_GPU_CODEGEN:-1}"
case "$codegen" in 1|2) ;; *) echo "CCLD_GPU_CODEGEN must be 1 or 2" >&2; exit 2;; esac
mkdir -p "$directory"
exec 9>"$directory/.ccld-build.lock"
flock -n 9 || { echo "Another build is using $directory" >&2; exit 1; }
linker_flags=""
case "${CCLD_USE_LINK_CACHE:-0}" in
  0) ;;
  1)
    cache="$directory/.ccld-device-cache"
    [[ "$cache" =~ ^[a-zA-Z0-9_./+-]+$ && ! -L "$cache" ]] || { echo "Use a private build path without spaces" >&2; exit 2; }
    mkdir -p -m 700 "$cache"
    [[ -O "$cache" ]] || { echo "The link cache must be private to the builder" >&2; exit 2; }
    chmod 700 "$cache"
    install -m 700 "$root/tools/ccld-deploy/device-link-cache.py" "$cache/lld"
    linker_flags="-B$cache/ "
    ;;
  *) echo "CCLD_USE_LINK_CACHE must be 0 or 1" >&2; exit 2 ;;
esac
args=(-S "$root" -B "$directory" -G Ninja -DHAVE_PARALLEL_JOBS=OFF
  -DCMAKE_BUILD_TYPE=Release "-DGPU_TARGETS=$arch" -DCOLLTRACE=ON
  "-DCCLD_HOST_INPUT=$host_input"
  -DFAULT_INJECTION=OFF -DCCLD_FAULT_INJECTION=OFF -DBUILD_TESTS=OFF
  -DROCM_PATH="$ROCM_PATH" -DCMAKE_CXX_COMPILER="$ROCM_PATH/bin/hipcc"
  -DCMAKE_C_COMPILER="$ROCM_PATH/bin/hipcc" -DONLY_FUNCS:STRING=
  "-DCMAKE_SHARED_LINKER_FLAGS=${linker_flags}-Xoffload-linker --lto-O1 -Xoffload-linker --lto-CGO$codegen -Xoffload-linker --lto-partitions=16")
# Reconfiguring writes generated device sources afresh. Let Ninja handle ordinary
# source, header and CMake dependencies. Reconfigure on generator/option changes.
fingerprint() {
  {
    printf '%s\0' "${args[@]}" "$HIP_PATH" "$CMAKE_PREFIX_PATH" "${CXXFLAGS:-}" "${CFLAGS:-}" "${LDFLAGS:-}" "${HIPCC_COMPILE_FLAGS_APPEND:-}" "${HIPCC_LINK_FLAGS_APPEND:-}"
    cmake --version
    "$ROCM_PATH/bin/hipcc" --version
    sha256sum "$ROCM_PATH/include/rccl/rccl.h"
    find src/device -name '*.py' -type f -print0 | LC_ALL=C sort -z | xargs -0 -r sha256sum
  } | sha256sum | cut -d' ' -f1
}
key=$(fingerprint)
stamp="$directory/.ccld-config.sha256"
cache="$directory/CMakeCache.txt"
if [[ -s "$cache" && -s "$directory/build.ninja" && -s "$stamp" &&
      "$(cat "$stamp")" == "$key $(sha256sum "$cache" | cut -d' ' -f1)" ]]; then
  echo 'Reusing CMake configuration. Ninja will check native dependencies.'
else
  time cmake "${args[@]}"
fi
if grep -Eq '^ONLY_FUNCS:[^=]+=.' "$cache"; then
  echo 'Restricted kernel selection is not supported for training deployment.' >&2
  exit 1
fi
time cmake --build "$directory" --target rccl --parallel "${JOBS:-12}" -- -d stats
printf '%s %s\n' "$key" "$(sha256sum "$cache" | cut -d' ' -f1)" > "$stamp.tmp"
mv "$stamp.tmp" "$stamp"
cmp "$ROCM_PATH/include/rccl/rccl.h" "$directory/include/rccl/rccl.h"
python3 tools/ccld-deploy/check-native.py "$directory/librccl.so" "$ROCM_PATH/lib/librccl.so"
