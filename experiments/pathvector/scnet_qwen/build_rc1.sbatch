#!/usr/bin/env bash
set -eo pipefail
umask 077
cd "$SLURM_SUBMIT_DIR"
read -ra site_modules <<< "${CCLD_SCALE_MODULES:?site compiler and DTK modules}"
module load "${site_modules[@]}"
set -u
dtk="${ROCM_PATH:?DTK prefix}"
arch="${CCLD_SCALE_ARCH:?architecture from allocated HIP preflight}"
python3 src/scnet_qwen/build_rc1.py "${CCLD_RCCL_SOURCE:?locked source}" "$PWD/source"
export CXX="$dtk/bin/hipcc" CC="$dtk/bin/hipcc"
funcs='AllReduce RING/TREE SIMPLE Sum/PreMulSum f32/bf16/i32/i64/i8/u8|AllGather RING SIMPLE Sum i8|Broadcast RING SIMPLE Sum i8|ReduceScatter RING SIMPLE Sum/PreMulSum f32/bf16|SendRecv RING SIMPLE Sum i8'
cmake -S source -B build -DCMAKE_BUILD_TYPE=Release "-DCMAKE_PREFIX_PATH=$dtk;$dtk/hip;$dtk/.hyhal" \
    -DROCM_PATH="$dtk" -DGPU_TARGETS="$arch" -DCOMPILING_TARGETS="$arch" -DCOLLTRACE=ON \
    -DCCLD_FAULT_INJECTION=ON -DBUILD_TESTS=OFF "-DONLY_FUNCS=$funcs"
cmake --build build --parallel "$SLURM_CPUS_PER_TASK"
"$dtk/bin/hipcc" -std=c++17 -shared -fPIC --offload-arch="$arch" -x hip src/training_phase_controls/fixture.cu -o libphasefixture.so
# The interposer resolves HIP symbols at runtime. Avoid a direct HIP dependency
# so it also exercises the same symbol resolution in the CPU-side ELF test.
make -C src/passive_handoff hip CXX=c++ DTK_HOME="$dtk" OUT="$PWD"
python3 src/passive_handoff/test_elf.py hip libccld_passive_hip.so
nm -D build/librccl.so.1.0 | awk '/w ccld(PassiveEnter|TakeTrainingControl)$/'
sha256sum build/librccl.so.1.0 libphasefixture.so libccld_passive_hip.so > library.sha256
