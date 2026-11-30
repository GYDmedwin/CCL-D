"""Expose an experimental one-time acknowledgement after the unchanged worker installs its registry."""
from pathlib import Path
import sys

p=Path(sys.argv[1])
source=p.read_text()
point='        self.counters["registry_ready_ns"] = time.monotonic_ns()'
if source.count(point)!=1:raise RuntimeError("unexpected worker source")
source=source.replace(point,point+'''
        atomic_json(self.run_dir / "registration-ack.json", dict(host=self.host,
                    ready_ns=self.counters["registry_ready_ns"],communicators=[f"{c:016x}" for c in layout.domains]))''')
p.write_text(source)
