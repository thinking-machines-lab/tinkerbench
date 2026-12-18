#!/usr/bin/env python3
"""Memory guard of the agent sandbox. Runs as root from the image entrypoint, and only under gVisor.

Why: the sandbox runtime kills the whole sandbox when its memory passes memory_mb. In gVisor
that budget holds the agent's processes (MemTotal - MemAvailable in /proc/meminfo) and the files on the root
filesystem (capped by storage_mb, not visible in /proc/meminfo). Before the sum reaches the limit, this guard kills
the agent's largest process (SIGKILL), as the Linux OOM killer would, so the run goes on. A process that matches
PROTECT is never killed. It logs a snapshot every 5 minutes and every kill to /var/log/tb-memguard.log (JSON lines),
and writes a note the agent can read to /run/tb-memguard/KILLED.txt. Under runc, /proc/meminfo and the root
filesystem show the host, not the container, and the kernel's OOM killer already handles the container's memory
limit, so the guard exits. It also exits when the root filesystem is not in memory: not tmpfs or overlay, or far
larger than memory (over 4 times MemTotal or 1 TiB), as with a host-backed root.
"""

import json
import os
import pwd
import signal
import time

LOG = "/var/log/tb-memguard.log"
NOTE_DIR = "/run/tb-memguard"
GIB = 1 << 30
MARGIN = 5 * GIB  # act when processes + files pass memory_mb minus this
INTERVAL = 1.0
SNAPSHOT_EVERY = 300
MIN_VICTIM_RSS = 256 << 20
PROTECT = ("claude", "codex", "opencode", "agy", "antigravity", "gemini", "kimi", "mimo")
INTERPRETERS = ("python", "node", "bun", "deno")  # for these, the script they run names the program
GVISOR_VERSION = "#1 SMP Sun Jan 10 15:06:54 PST 2016"  # the fixed kernel version gVisor reports in /proc/version


def log(event, **fields):
    try:
        with open(LOG, "a") as f:
            f.write(json.dumps({"t": round(time.time()), "event": event, **fields}) + "\n")
    except OSError:
        pass


def meminfo():
    vals = {}
    with open("/proc/meminfo") as f:
        for line in f:
            k, v = line.split(":", 1)
            vals[k] = int(v.split()[0]) * 1024
    return vals["MemTotal"], vals["MemTotal"] - vals.get("MemAvailable", vals["MemFree"])


def files_used():
    st = os.statvfs("/")
    return (st.f_blocks - st.f_bfree) * st.f_frsize


def agent_procs(uid):
    out = []
    for pid in os.listdir("/proc"):
        if not pid.isdigit():
            continue
        try:
            with open(f"/proc/{pid}/status") as f:
                status = dict(line.split(":", 1) for line in f if ":" in line)
            if int(status["Uid"].split()[0]) != uid:
                continue
            rss = int(status.get("VmRSS", "0 kB").split()[0]) * 1024
            with open(f"/proc/{pid}/cmdline", "rb") as f:
                cmd = f.read().replace(b"\0", b" ").decode("utf-8", "replace").strip()
            out.append((rss, int(pid), cmd or status.get("Name", "").strip()))
        except (OSError, KeyError, ValueError):
            continue
    return sorted(out, reverse=True)


def protected(cmd):
    args = cmd.split() if cmd else []
    head = args[0] if args else ""
    names = [os.path.basename(head)]
    if names[0].startswith(INTERPRETERS):
        script = next((x for x in args[1:] if not x.startswith("-")), "")
        names.append(os.path.basename(script))
    return any(p in n for n in names for p in PROTECT) or "/claude" in head


def root_fs():
    """(fstype, size in bytes) of the root filesystem."""
    with open("/proc/mounts") as f:
        roots = [p[2] for p in (line.split() for line in f) if len(p) > 2 and p[1] == "/"]
    st = os.statvfs("/")
    return (roots[-1] if roots else ""), st.f_blocks * st.f_frsize


def why_off():
    """None under gVisor with the root filesystem in memory; otherwise why the guard stays off."""
    try:
        with open("/proc/version") as f:
            if GVISOR_VERSION not in f.read():
                return "not gVisor"
        fstype, size = root_fs()
        if fstype not in ("tmpfs", "overlay"):
            return f"root filesystem is {fstype or 'unknown'}"
        if size > 4 * meminfo()[0] or size > 1 << 40:
            return "root filesystem is far larger than memory"
    except (OSError, ValueError, KeyError) as e:
        return repr(e)[:200]
    return None


def main():
    off = why_off()
    if off:
        log("off", reason=off)
        return
    try:
        uid = pwd.getpwnam("agent").pw_uid
    except KeyError:
        uid = 1000
    os.makedirs(NOTE_DIR, mode=0o755, exist_ok=True)
    total, _ = meminfo()
    log("start", mem_total_gib=round(total / GIB, 2), margin_gib=MARGIN / GIB, pid=os.getpid())
    peak, last_snap, kills = 0, 0.0, 0
    while True:
        try:
            total, used = meminfo()
            files = files_used()
            peak = max(peak, used + files)
            now = time.time()
            if used + files > total - MARGIN:
                victims = [p for p in agent_procs(uid) if not protected(p[2]) and p[0] >= MIN_VICTIM_RSS]
                if victims:
                    rss, pid, cmd = victims[0]
                    os.kill(pid, signal.SIGKILL)
                    kills += 1
                    top = [{"pid": p, "rss_gib": round(r / GIB, 2), "cmd": c[:160]} for r, p, c in agent_procs(uid)[:6]]
                    log("kill", pid=pid, rss_gib=round(rss / GIB, 2), cmd=cmd[:300], used_gib=round(used / GIB, 2),
                        files_gib=round(files / GIB, 2), total_gib=round(total / GIB, 2), top=top, kills=kills)
                    try:
                        with open(f"{NOTE_DIR}/KILLED.txt", "a") as f:
                            f.write(f"{time.strftime('%H:%M:%S')} memory guard killed pid {pid} ({rss / GIB:.1f} GiB): "
                                    f"processes {used / GIB:.1f} GiB + files {files / GIB:.1f} GiB were near the "
                                    f"sandbox's {total / GIB:.1f} GiB. Command: {cmd[:200]}\n")
                    except OSError:
                        pass
                    time.sleep(2)
                    continue
                if now - last_snap > 30:
                    log("near-limit-no-victim", used_gib=round(used / GIB, 2), files_gib=round(files / GIB, 2))
                    last_snap = now
            if now - last_snap > SNAPSHOT_EVERY:
                top = [{"pid": p, "rss_gib": round(r / GIB, 2), "cmd": c[:120]} for r, p, c in agent_procs(uid)[:5]]
                log("snapshot", used_gib=round(used / GIB, 2), files_gib=round(files / GIB, 2),
                    peak_gib=round(peak / GIB, 2), kills=kills, top=top)
                last_snap = now
        except Exception as e:  # the guard must keep running
            log("error", error=repr(e)[:300])
        time.sleep(INTERVAL)


if __name__ == "__main__":
    main()
