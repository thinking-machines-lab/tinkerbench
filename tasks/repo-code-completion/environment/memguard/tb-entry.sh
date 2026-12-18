#!/bin/sh
# Image entrypoint: start the root memory guard once, then run the command.
if [ "$(id -u)" = 0 ] && ! { [ -s /run/tb-memguard.pid ] && kill -0 "$(cat /run/tb-memguard.pid)" 2>/dev/null; }; then
  setsid python3 -I /usr/local/sbin/tb-memguard.py </dev/null >>/var/log/tb-memguard.log 2>&1 &
  echo $! > /run/tb-memguard.pid
fi
exec "$@"
