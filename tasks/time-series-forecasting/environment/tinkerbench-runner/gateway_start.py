"""Entrypoint of the tinker-gateway container (root), the only container given your Tinker key.

Writes the key and the gateway config to /etc/tinker-proxy (root-only; the grader reads them after the agent phase),
starts the gateway (gw_launch.py) on 127.0.0.1:8000, then bridge.py on /run/tinker-bridge/api.sock for the task's
container, and marks itself ready. With a time limit it writes the start and deadline to /run/tinker/clock.txt.
Settings come from runner.json (the budget and the model prices; no secret in it).
"""

import json
import os
import signal
import socket
import subprocess
import sys
import time
from pathlib import Path

RUNNER = Path("/opt/tinkerbench-runner")
ETC, STATE, RUN, BRIDGE = (
    Path(p)
    for p in ("/etc/tinker-proxy", "/var/lib/tinker-proxy", "/run/tinker", "/run/tinker-bridge")
)
KEY_FILE, CONFIG = ETC / "key", ETC / "config.json"
LAUNCHER = Path("/opt/tinker-proxy/gw_launch.py")
LOG = "/var/log/tinker-proxy.log"
PORT = 8000


def say(message):
    print(f"tinker-gateway: {message}", flush=True)


def write_private(path, text, mode=0o600):
    new = path.with_name(path.name + ".new")
    fd = os.open(new, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, mode)
    with os.fdopen(fd, "w") as f:
        f.write(text)
    os.chmod(new, mode)
    os.replace(new, path)


def wait_for(check, seconds, what, proc=None):
    deadline = time.time() + seconds
    while time.time() < deadline:
        if check():
            return
        if proc is not None and proc.poll() is not None:
            break
        time.sleep(0.5)
    tail = Path(LOG).read_text(errors="replace")[-3000:] if Path(LOG).exists() else ""
    sys.exit(f"tinker-gateway: {what} did not happen; gateway log tail:\n{tail}")


def listening():
    try:
        socket.create_connection(("127.0.0.1", PORT), timeout=2).close()
        return True
    except OSError:
        return False


def main():
    settings = json.loads((RUNNER / "runner.json").read_text())
    key = os.environ.pop("TINKER_API_KEY", "").strip()
    if not key:
        sys.exit("tinker-gateway: TINKER_API_KEY is not set (export it before `harbor run`)")
    if key == settings["agent_key"]:
        sys.exit(
            "tinker-gateway: TINKER_API_KEY is the agent's placeholder key, not your Tinker key"
        )
    os.umask(0o077)
    for folder, mode in ((ETC, 0o700), (STATE, 0o700), (RUN, 0o755), (BRIDGE, 0o700)):
        folder.mkdir(parents=True, exist_ok=True)
        os.chmod(folder, mode)
    (BRIDGE / "ready").unlink(missing_ok=True)
    config = {
        "upstream": settings["upstream"],
        "key_file": str(KEY_FILE),
        "ledger": str(STATE / "ledger.jsonl"),
        "requests": str(STATE / "requests.jsonl"),
        "usage_file": str(RUN / "usage.json"),
        "log": LOG,
        "listen": {"host": "127.0.0.1", "port": PORT},
        "agent_key": settings["agent_key"],
        "budget_usd": settings["budget_usd"],
        "time_limit_sec": settings["time_limit_sec"],
        "models": settings["models"],
        "start_checkpoints": settings["start_checkpoints"],
    }
    write_private(KEY_FILE, key)
    write_private(CONFIG, json.dumps(config))
    write_private(LAUNCHER, (RUNNER / "gw_launch.py").read_text(), mode=0o700)
    env = {k: v for k, v in os.environ.items() if k != "TINKER_API_KEY"}
    with open(LOG, "ab") as log:
        gateway = subprocess.Popen(
            [sys.executable, "-I", str(LAUNCHER), "--config", str(CONFIG)],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    wait_for(listening, 120, "the gateway listening on 127.0.0.1:8000", gateway)
    usage = RUN / "usage.json"
    wait_for(lambda: usage.exists() and usage.stat().st_size > 0, 60, "the usage file", gateway)
    if settings["time_limit_sec"]:
        u = json.loads(usage.read_text())
        fmt = lambda t: time.strftime("%Y-%m-%d %H:%M:%S UTC", time.gmtime(t))  # noqa: E731
        limit = u["time_limit_sec"]
        write_private(
            RUN / "clock.txt",
            f"started   {fmt(u['started_at'])}\ndeadline  "
            f"{fmt(u['started_at'] + limit)} ({limit / 3600:g} h)\n",
            mode=0o644,
        )
    with open("/var/log/tinker-bridge.log", "ab") as log:
        bridge = subprocess.Popen(
            [
                sys.executable,
                "-I",
                str(RUNNER / "bridge.py"),
                "unix",
                str(BRIDGE / "api.sock"),
                f"127.0.0.1:{PORT}",
            ],
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    wait_for(lambda: (BRIDGE / "api.sock").exists(), 30, "the bridge socket", bridge)
    write_private(BRIDGE / "ready", "ready\n", mode=0o600)
    say(
        f"ready: budget {settings['budget_usd']:g} USD, {len(config['models'])} models, upstream {config['upstream']}"
    )

    def stop(*_):
        for proc in (bridge, gateway):
            if proc.poll() is None:
                proc.terminate()
        sys.exit(0)

    signal.signal(signal.SIGTERM, stop)
    signal.signal(signal.SIGINT, stop)
    while all(proc.poll() is None for proc in (gateway, bridge)):
        time.sleep(2)
    # One of them stopped: stop relaying, but stay up so the records and logs stay readable.
    for name, proc in (("gateway", gateway), ("bridge", bridge)):
        if proc.poll() is not None:
            say(f"the {name} stopped (exit {proc.returncode}); see {LOG}")
        else:
            proc.terminate()
    (BRIDGE / "ready").unlink(missing_ok=True)
    while True:
        signal.pause()


if __name__ == "__main__":
    main()
