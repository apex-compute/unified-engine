#!/usr/bin/env bash
# Camera preview server.   ./cameras.sh start | stop | status
cd "$(dirname "${BASH_SOURCE[0]}")"; . ./env.sh
case "${1:-}" in
  start)  pgrep -f camera_server.py >/dev/null && { echo "already running"; exit 0; }
          nohup python camera_server.py > camera_server.log 2>&1 < /dev/null &
          sleep 3; pgrep -f camera_server.py >/dev/null && echo "running: http://$(hostname -I | cut -d" " -f1):8080" || { echo "failed:"; cat camera_server.log; exit 1; } ;;
  stop)   pkill -f camera_server.py && echo stopped || echo "not running" ;;
  status) pgrep -af camera_server.py || echo "not running" ;;
  *) echo "usage: $0 start|stop|status" >&2; exit 1 ;;
esac
