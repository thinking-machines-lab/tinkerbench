"""Start the gateway from a configuration file.

The configuration and the key file belong to root and are readable by root only. The run reads
its spend and its time from the usage file, which this process writes.
"""

import argparse
import asyncio
import json
import logging
import os
import resource
import tempfile
import time
from pathlib import Path

from aiohttp import web

from .ledger import Ledger
from .server import build

USAGE_EVERY = 2  # seconds
# Each open request holds a socket from the agent and a socket to the service. A soft limit of
# 1024 open files is too few for the relays of hundreds of parallel requests.
OPEN_FILES = 65536


def write_usage(path, snapshot):
    """Replace the usage file in one step, so a reader never sees half of it."""
    directory = os.path.dirname(path) or "."
    fd, temporary = tempfile.mkstemp(dir=directory)
    with os.fdopen(fd, "w", encoding="utf-8") as handle:
        json.dump(snapshot, handle, indent=1, sort_keys=True)
        handle.write("\n")
    os.chmod(temporary, 0o644)
    os.replace(temporary, path)


def raise_file_limit(want=OPEN_FILES):
    """Raise the soft limit of open files to `want`, but not above the hard limit. Return it."""
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = want if hard == resource.RLIM_INFINITY else min(want, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
        return target
    return soft


def main(argv=None):
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    args = parser.parse_args(argv)
    config = json.loads(Path(args.config).read_text())
    key = Path(config["key_file"]).read_text().strip()

    logging.basicConfig(
        level=logging.INFO, filename=config.get("log"), format="%(asctime)s %(message)s"
    )
    logging.info("open file limit %s", raise_file_limit())
    requests = Ledger(config["requests"], sync=False) if config.get("requests") else None
    app = build(config, key, Ledger(config["ledger"]), requests)
    meter = app["gateway"].meter

    if usage := config.get("usage_file"):
        # The clock and the prices of tinker-usage. The agent starts a few seconds after the
        # gateway.
        fixed = {
            "started_at": time.time(),
            "time_limit_sec": config.get("time_limit_sec"),
            "prices": {model: entry["prices"] for model, entry in sorted(config["models"].items())},
        }

        async def publish():
            while True:
                try:
                    write_usage(usage, {**meter.snapshot(), **fixed, "updated_at": time.time()})
                except OSError:  # a full disk, for example: try again at the next turn
                    logging.exception("the usage file was not written")
                await asyncio.sleep(USAGE_EVERY)

        async def start(app):
            app["usage"] = asyncio.create_task(publish())

        app.on_startup.append(start)

    listen = config.get("listen", {})
    web.run_app(
        app,
        host=listen.get("host", "127.0.0.1"),
        port=listen.get("port", 8000),
        backlog=1024,
        print=None,
        access_log=None,
    )


if __name__ == "__main__":
    main()
