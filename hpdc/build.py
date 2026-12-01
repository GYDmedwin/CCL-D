"""Build an isolated HPDC installation from a pinned NCCL or RCCL tree."""
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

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
        "-DCOLLTRACE=ON", "-DCCLD_FAULT_INJECTION=OFF", "-DBUILD_TESTS=OFF",
    ]
    run(*command)
    run("cmake", "--build", build, "--parallel", jobs)
    return build / "librccl.so.1.0", "hip", "libccld_passive_hip.so"


def build(args):
    selection = VERSIONS[args.backend]
    sdk = args.sdk.resolve()
    output = args.output.resolve()
    output.mkdir(parents=True)
    source = output / "source"
    unpack_source(selection, source, args.checkout, args.archive)
    probe = source / "src/misc/ccld.cc"
    modified = probe.with_name("ccld-hpdc.cc")
    run(sys.executable, HANDOFF / "patch_host.py", probe, modified)
    modified.replace(probe)
    built = build_native(args.backend, source, output / "native", sdk, args.arch, args.jobs)
    package_build(args, output, sdk, built)


def package_build(args, output, sdk, built):
    selection = VERSIONS[args.backend]
    library, target, sidecar = built
    if not library.is_file():
        raise FileNotFoundError(library)
    lib = output / "lib"
    lib.mkdir()
    (lib / library.name).symlink_to(os.path.relpath(library, lib))
    run("make", "-C", HANDOFF, target, f"OUT={lib}", f"CUDA_HOME={sdk}", f"DTK_HOME={sdk}")
    symbols = subprocess.check_output(["nm", "-D", str(library)], text=True)
    for name in ("ccldPassiveEnter", "ccldPassiveDiscard"):
        if not re.search(r"\bw " + name + r"$", symbols, re.MULTILINE):
            raise ValueError(f"missing weak symbol {name} in {library}")
    python_dir = output / "python"
    shutil.copytree(ROOT / "ccld", python_dir / "ccld", ignore=shutil.ignore_patterns("__pycache__", "*.so", "*.pyc"))
    run(sys.executable, python_dir / "ccld/analyzer/scope/build.py")
    manifest = dict(backend=args.backend, base_commit=selection["commit"], version=selection["version"],
                    arch=args.arch, library=f"lib/{library.name}", handoff=f"lib/{sidecar}")
    files = [output / manifest["library"], output / manifest["handoff"]]
    files.extend(sorted(python_dir.rglob("*.so")))
    manifest["sha256"] = {str(path.relative_to(output)): file_sha(path) for path in files}
    (output / "build.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(output / "build.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("backend", choices=("nccl", "rccl"))
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--sdk", type=Path, help="CUDA toolkit or HIP/DTK prefix")
    parser.add_argument("--arch", required=True, help="target CUDA sm_* or HIP gfx* architecture")
    parser.add_argument("--jobs", type=int, default=8)
    source = parser.add_mutually_exclusive_group()
    source.add_argument("--checkout", type=Path, help="existing Git checkout containing the pinned commit")
    source.add_argument("--archive", type=Path, help="pinned uncompressed git archive, for offline builds")
    args = parser.parse_args()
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
