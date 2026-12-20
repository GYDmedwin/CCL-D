"""Build the optional decoder locally with the target analyzer's Python."""
from pathlib import Path
import shlex
import subprocess
import sysconfig
import tempfile


def build():
    here = Path(__file__).resolve().parent
    output = here / ('_snapshot_batch' + sysconfig.get_config_var('EXT_SUFFIX'))
    with tempfile.TemporaryDirectory(dir=here) as folder:
        tmp = Path(folder) / output.name
        subprocess.run([*shlex.split(sysconfig.get_config_var('LDSHARED')),
                        '-O3', '-fPIC', '-std=c11', '-I' + sysconfig.get_path('include'),
                        str(here / 'snapshot_batch.c'), '-o', str(tmp)], check=True)
        tmp.replace(output)


if __name__ == '__main__':
    build()
