"""Relay bytes between a TCP address and a Unix socket, both ways.

    python3 -I bridge.py tcp  127.0.0.1:8000 /run/tinker-bridge/api.sock   # listen on TCP, connect to the socket
    python3 -I bridge.py unix /run/tinker-bridge/api.sock 127.0.0.1:8000   # listen on the socket, connect to TCP

The task's container has no network during the agent phase, so it reaches the gateway container through a Unix
socket on a shared volume. Bytes pass through unchanged and are not logged.
"""

import asyncio
import os
import resource
import sys

CHUNK = 1 << 16


def raise_file_limit():
    soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
    target = 65536 if hard == resource.RLIM_INFINITY else min(65536, hard)
    if soft != resource.RLIM_INFINITY and soft < target:
        resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))


async def pipe(reader, writer):
    try:
        while data := await reader.read(CHUNK):
            writer.write(data)
            await writer.drain()
    except (ConnectionError, OSError):
        pass
    finally:
        try:  # pass on the end of this direction; the other stays open
            if writer.can_write_eof():
                writer.write_eof()
        except (OSError, RuntimeError):
            pass


def handler(connect):
    async def handle(reader, writer):
        try:
            up_reader, up_writer = await connect()
        except OSError as error:
            print(f"bridge: cannot connect: {error}", file=sys.stderr, flush=True)
            writer.close()
            return
        await asyncio.gather(pipe(reader, up_writer), pipe(up_reader, writer))
        for w in (writer, up_writer):
            w.close()

    return handle


def host_port(text):
    host, _, port = text.rpartition(":")
    return host, int(port)


async def main(mode, listen, target):
    if mode == "tcp":
        host, port = host_port(listen)
        server = await asyncio.start_server(
            handler(lambda: asyncio.open_unix_connection(target)), host, port, backlog=1024
        )
    elif mode == "unix":
        if os.path.exists(listen):
            os.unlink(listen)  # a socket left by an earlier start of this container
        host, port = host_port(target)
        old = os.umask(0o077)  # the socket is for root only
        server = await asyncio.start_unix_server(
            handler(lambda: asyncio.open_connection(host, port)), listen, backlog=1024
        )
        os.umask(old)
    else:
        sys.exit(f"bridge: mode must be tcp or unix, not {mode!r}")
    print(f"bridge: {mode} {listen} -> {target}", file=sys.stderr, flush=True)
    async with server:
        await server.serve_forever()


if __name__ == "__main__":
    if len(sys.argv) != 4:
        sys.exit(__doc__)
    raise_file_limit()
    asyncio.run(main(*sys.argv[1:]))
