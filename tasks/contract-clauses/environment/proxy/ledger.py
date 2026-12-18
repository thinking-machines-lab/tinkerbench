"""Append-only JSON lines: the ledger of what a run did on Tinker, and the request log."""

import json
import os
import threading
import time


class Ledger:
    def __init__(self, path, sync=True):
        self.path = path
        self.sync = sync  # each line reaches the disk before write() returns
        self._lock = threading.Lock()
        self._file = open(path, "a", encoding="utf-8")

    def write(self, event, **fields):
        line = json.dumps({"time": time.time(), "event": event, **fields}, sort_keys=True)
        with self._lock:
            self._file.write(line + "\n")
            self._file.flush()
            if self.sync:
                os.fsync(self._file.fileno())

    def close(self):
        with self._lock:
            self._file.close()
