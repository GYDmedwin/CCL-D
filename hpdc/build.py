"""Build an isolated HPDC installation from a pinned NCCL or RCCL tree."""
import argparse
import json
import os
import platform
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import sysconfig
import tempfile

from . import rccl_base
from .scoring.holdout_run import file_sha

ROOT = Path(__file__).resolve().parents[1]
HANDOFF = ROOT / "backends/handoff"
VERSIONS = json.loads((ROOT / "backends/versions.json").read_text())


def run(*command, **kwargs):
    subprocess.run([str(x) for x in command], check=True, **kwargs)


def unpack_source(selection, output, checkout, archive):
    """Export the pinned Git tree without changing the selected checkout."""
    output.mkdir()
    with tempfile.TemporaryDirectory(dir=output.parent) as temp:
        scratch = Path(temp)
        if archive is None:
            if checkout is None:
                checkout = scratch / "base"
                run("git", "init", "--bare", "--quiet", checkout)
                run("git", "-C", checkout, "fetch", "--quiet", "--depth=1", "--no-tags",
                    VERSIONS["repository"], selection["commit"])
            archive = scratch / "source.tar"
            run("git", "-C", checkout, "archive", "--format=tar", "--output", archive, selection["commit"])
        with archive.open("rb") as fd:
            revision = subprocess.check_output(["git", "get-tar-commit-id"], stdin=fd, text=True).strip()
        if revision != selection["commit"]:
            raise ValueError(f"expected source commit {selection['commit']}, found {revision}")
        run("tar", "--extract", "--file", archive, "--directory", output, "--no-same-owner")


def find_hipify(sdk):
    locations = (sdk / "bin/hipify-perl", sdk / "hip/bin/hipify-perl", sdk / "hip/bin/hipify/hipify-perl")
    for path in locations:
        if path.is_file() and os.access(path, os.X_OK):
            return path
    if command := shutil.which("hipify-perl"):
        return command
    raise FileNotFoundError("hipify-perl was not found in the HIP SDK or PATH")


def build_c_adapter(tools):
    """Build the adapter for the Python ABI used to invoke the package builder."""
    link = shlex.split(sysconfig.get_config_var("LDSHARED"))
    include = sysconfig.get_path("include")
    suffix = sysconfig.get_config_var("EXT_SUFFIX")
    libraries = ["-ldl"] if sys.platform.startswith("linux") else []
    arch = ["-arch", platform.machine()] if sys.platform == "darwin" else []
    run(*link, *arch, "-O3", "-std=c11", "-fPIC", f"-I{include}", tools / "_native_fast.c",
        "-o", tools / ("_native_fast" + suffix), *libraries)


def build_native(backend, source, build, sdk, arch, jobs):
    if backend == "nccl":
        suffix = arch.removeprefix("sm_")
        run("make", "-C", source, f"-j{jobs}", "src.build", f"BUILDDIR={build}", f"CUDA_HOME={sdk}",
            f"NVCC_GENCODE=-gencode=arch=compute_{suffix},code={arch}")
        return build / "lib/libnccl.so.2", "cuda-deferred-production", "libccld_passive_cuda.so"

    compiler = sdk / "bin/hipcc"
    command = [
        "cmake", "-S", source, "-B", build, "-DCMAKE_BUILD_TYPE=Release",
        f"-DCMAKE_C_COMPILER={compiler}", f"-DCMAKE_CXX_COMPILER={compiler}",
        f"-Dhipify-perl_executable={find_hipify(sdk)}",
        f"-DCMAKE_PREFIX_PATH={sdk};{sdk / 'hip'};{sdk / '.hyhal'}", f"-DROCM_PATH={sdk}",
        f"-DGPU_TARGETS={arch}", f"-DCOMPILING_TARGETS={arch}",
        "-DHAVE_PARALLEL_JOBS=OFF", "-DCOLLTRACE=ON", "-DCCLD_FAULT_INJECTION=OFF", "-DBUILD_TESTS=OFF",
    ]
    run(*command)
    run("cmake", "--build", build, "--target", "rccl", "--parallel", jobs)
    return build / "librccl.so.1.0", "hip-production", "libccld_passive_hip.so"


def build(args):
    selection = VERSIONS[args.backend]
    sdk = args.sdk.resolve()
    output = args.output.resolve()
    if args.release:
        rccl_base.require_current(VERSIONS)
    output.mkdir(parents=True)
    source = output / "source"
    unpack_source(selection, source, args.checkout, args.archive)
    proof = None
    if args.backend == "rccl":
        proof = rccl_base.verify(ROOT, source, selection)
    else:
        probe = source / "src/misc/ccld.cc"
        modified = probe.with_name("ccld-hpdc.cc")
        run(sys.executable, HANDOFF / "patch_host.py", probe, modified)
        modified.replace(probe)
    built = build_native(args.backend, source, output / "native", sdk, args.arch, args.jobs)
    package_build(args, output, sdk, built, proof)


def package_build(args, output, sdk, built, proof):
    selection = VERSIONS[args.backend]
    library, target, sidecar = built
    if not library.is_file():
        raise FileNotFoundError(library)
    lib = output / "lib"
    lib.mkdir()
    (lib / library.name).symlink_to(os.path.relpath(library, lib))
    run("make", "-C", HANDOFF, target, f"OUT={lib}", f"CUDA_HOME={sdk}", f"DTK_HOME={sdk}")
    symbols = subprocess.check_output(["nm", "-D", str(library)], text=True)
    required = ["ccldPassiveEnter", "ccldPassiveDiscard"]
    if args.backend == "rccl":
        required.extend(["ccldPassiveComplete", "ccldPassiveRecordPrivateCompletionEvent",
                         "ccldPassivePpEndpoint", "ccldPassivePpLaunched"])
    for name in required:
        if not re.search(r"\bw " + name + r"$", symbols, re.MULTILINE):
            raise ValueError(f"missing weak symbol {name} in {library}")
    python_dir = output / "python"
    shutil.copytree(ROOT / "ccld", python_dir / "ccld", ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"))
    if args.backend == "rccl":
        rccl_base.install_common(output / "source", python_dir, proof)
    run(sys.executable, python_dir / "ccld/analyzer/scope/build.py")
    if args.backend == "rccl":
        build_c_adapter(python_dir / "ccld/tools")
    manifest = dict(backend=args.backend, base_commit=selection["commit"], version=selection["version"],
                    arch=args.arch, library=f"lib/{library.name}", handoff=f"lib/{sidecar}")
    files = [output / manifest["library"], output / manifest["handoff"]]
    if args.backend == "rccl":
        run("make", "-C", HANDOFF, "dp-reader", f"OUT={lib}")
        manifest["dp_reader"] = "lib/libccld_dp_reader.so"
        files.append(output / manifest["dp_reader"])
    files.extend(sorted(python_dir.rglob("*.so")))
    manifest["sha256"] = {str(path.relative_to(output)): file_sha(path) for path in files}
    if args.backend == "rccl":
        manifest["dense_inputs"] = proof["sha256"]
        if args.release:
            manifest["verified_rccl_head"] = rccl_base.require_current(VERSIONS)
    (output / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output / "build.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("nccl", "rccl"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sdk", type=Path, help="CUDA toolkit or HIP/DTK prefix")
    parser.add_argument("--arch", required=True, help="target CUDA sm_* or HIP gfx* architecture")
    parser.add_argument("--jobs", type=int, default=8)
    parser.add_argument("--release", action="store_true",
                        help="require the published rccl branch head before and after the build")
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkout", type=Path, help="existing Git checkout containing the pinned commit")
    source.add_argument("--archive", type=Path, help="pinned uncompressed git archive, for offline builds")
    args = parser.parse_args()
    if args.release and args.backend != "rccl":
        parser.error("--release checks the rccl branch only")
    namespace = "CUDA_HOME" if args.backend == "nccl" else "ROCM_PATH"
    if args.sdk is None and namespace in os.environ:
        args.sdk = Path(os.environ[namespace])
    pattern = r"sm_[0-9]+[a-z]?" if args.backend == "nccl" else r"gfx[0-9a-f]+"
    if not re.fullmatch(pattern, args.arch):
        parser.error(f"invalid {args.backend} architecture: {args.arch}")
    if args.sdk is None or args.jobs < 1:
        parser.error("provide the SDK and a positive job count")
    build(args)


if __name__ == "__main__":
    main()
