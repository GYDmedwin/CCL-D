"""Read only complete JSON lines from a live diagnostic journal."""
import json


class Journal:
    def __init__(self, path):
        self.path = path
        self.offset = 0

    def raw(self):
        try:
            stream = self.path.open("rb")
        except FileNotFoundError:
            return
        with stream:
            stream.seek(self.offset)
            for line in stream:
                if not line.endswith(b"\n"):
                    return
                self.offset += len(line)
                yield line

    def read(self):
        for line in self.raw():
            yield json.loads(line)
