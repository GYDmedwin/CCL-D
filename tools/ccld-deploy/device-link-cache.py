#!/usr/bin/env python3
"""Optional single-entry gfx936 link cache for a private DTK build directory.

Invoked as lld via hipcc -B. Only the simple AMDGPU LTO command is cacheable.
CPU linking and all unsupported commands always go to the original linker.
"""
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile


class Uncacheable(Exception):
    pass


def digest(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for b in iter(lambda: f.read(1024 * 1024), b''):
            h.update(b)
    return h.hexdigest()


def linker_inputs(real):
    # libLLVM and the dynamic linker may change independently of the driver.
    lines = subprocess.check_output(['ldd', real], text=True, env=dict(os.environ, LC_ALL='C'))
    deps = [real]
    for line in lines.splitlines():
        if not line.strip() or line.lstrip().startswith('linux-vdso.'):
            continue
        path = line.split('=>')[-1].strip().split(' (0x')[0]
        if not os.path.isabs(path):
            raise Uncacheable
        deps.append(Path(path))
    return [(str(p), digest(p)) for p in deps]


def fingerprint(real, args):
    if (args[:4] != ['-flavor', 'gnu', '-m', 'elf64_amdgpu'] or
            '-plugin-opt=mcpu=gfx936' not in args or args.count('-o') != 1 or
            os.getenv('LD_PRELOAD') or os.getenv('LLVM_PROFILE_FILE')):
        raise Uncacheable
    opts = {'--no-undefined', '-shared', '--whole-archive', '--no-whole-archive',
            '-plugin-opt=-amdgpu-internalize-symbols', '-plugin-opt=mcpu=gfx936',
            '-plugin-opt=-disable-speculative-loop-unswitch=true'}
    out = args.index('-o')+1
    if out >= len(args) or not os.path.isabs(args[out]) or not args[out].endswith('.out'):
        raise Uncacheable
    payload, n = [], 0
    for i, v in enumerate(args):
        if i == out:
            continue
        if i < 4 or v in opts or v == '-o' or re.fullmatch(
                r'(-plugin-opt=O|--lto-O|--lto-CGO|--lto-partitions=|-mllvm=-amdgpu-kernarg-preload-count=)[0-9]+',v):
            payload.append(v)
        elif os.path.isabs(v) and v.endswith(('.o','.a')) and Path(v).is_file():
            # Driver temporary names vary. Preserve input order, stem and content.
            stem = re.sub(r'-[0-9a-f]{6}(?=\.(?:o|a)$)', '', Path(v).name)
            payload.append((stem, digest(v)))
            n += 1
        else:
            raise Uncacheable
    if not n:
        raise Uncacheable
    env = sorted((k,v) for k,v in os.environ.items() if k.startswith(('LLVM_', 'AMDGPU_', 'HSA_', 'ROCM_', 'HIP_')))
    key = (digest(Path(__file__)), linker_inputs(real), env, payload)
    return hashlib.sha256(json.dumps(key).encode()).hexdigest(), Path(args[out])


def atomic_copy(src, dst):
    with tempfile.NamedTemporaryFile(dir=dst.parent, delete=False) as stage:
        temp = Path(stage.name)
    try:
        shutil.copyfile(src, temp)
        os.replace(temp, dst)
    finally:
        temp.unlink(missing_ok=True)


def main():
    real = Path(os.getenv("ROCM_PATH", "/opt/dtk")) / "llvm/bin/lld"
    args = sys.argv[1:]
    if real.samefile(__file__):
        raise SystemExit("Refusing a recursive linker path")
    cache = Path(__file__).absolute().parent
    blob = cache / 'device.out'
    meta = cache / 'device.json'
    try:
        if cache.stat().st_uid != os.getuid() or cache.stat().st_mode & 0o077:
            raise Uncacheable
        key, dst = fingerprint(real, args)
        if meta.is_file() and blob.is_file():
            stored = json.loads(meta.read_text())
            if (isinstance(stored, dict) and stored.get("key") == key and
                    stored.get("sha256") == digest(blob)):
                atomic_copy(blob, dst)
                print("CCL-D AMDGPU link cache hit", key[:12], file=sys.stderr)
                return 0
    except (Uncacheable, OSError, ValueError, subprocess.SubprocessError):
        print("CCL-D link cache bypass", file=sys.stderr)
        os.execv(real, [str(real), *args])
    print("CCL-D AMDGPU link cache miss", key[:12], file=sys.stderr)
    rc = subprocess.run([str(real), *args]).returncode
    if rc == 0 and dst.is_file() and dst.stat().st_size:
        try:
            atomic_copy(dst, blob)
            meta.write_text(json.dumps(dict(key=key, sha256=digest(blob))))
        except OSError as e:
            print("CCL-D link cache write skipped", e, file=sys.stderr)
    return rc

if __name__ == '__main__':
    raise SystemExit(main())
