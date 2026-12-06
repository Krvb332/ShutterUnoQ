#!/bin/sh
# Keeps vision.py running: restarts it 2 s after any crash. Log: ~/obloane-vision/vision.log
# Start (in background):  nohup ~/obloane-vision/run.sh >/dev/null 2>&1 &
# Stop:                   pkill -f obloane-vision/run.sh; pkill -f "^\.venv/bin/python vision\.py"
cd "$(dirname "$0")"
while true; do
  .venv/bin/python vision.py >> vision.log 2>&1
  echo "$(date +%T) vision.py s-a oprit (cod $?), repornesc" >> vision.log
  sleep 2
done
