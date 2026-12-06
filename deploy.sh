#!/bin/sh
# Copy everything to the UNO Q over SSH (the board has no rsync, so tar over ssh).
#   App Lab app (sketch + servo relay) -> ~/ArduinoApps/shutterunoq   (restarted)
#   Vision (MediaPipe, runs natively)  -> ~/obloane-vision
# Usage: ./deploy.sh [board]      default board: ShutterIsland.local
# One-time: ssh-copy-id -i ~/.ssh/unoq arduino@<board>, then on the board: ~/obloane-vision/setup_board.sh
set -e
BOARD="${1:-ShutterIsland.local}"
SSH="ssh -i $HOME/.ssh/unoq -o IdentitiesOnly=yes arduino@$BOARD"
APP=ArduinoApps/shutterunoq
cd "$(dirname "$0")"

# App Lab app: replace code files, drop leftovers from the old all-in-one version
COPYFILE_DISABLE=1 tar --no-xattrs -cf - app.yaml python sketch | $SSH "mkdir -p $APP && rm -f $APP/python/requirements.txt $APP/python/efficientdet_lite0.tflite && tar -xf - -C $APP"
COPYFILE_DISABLE=1 tar --no-xattrs --exclude background.npy --exclude shadows.npz --exclude object.npy --exclude exposure.txt --exclude shade_memory.json --exclude .venv --exclude vision.log -cf - -C native . | $SSH "mkdir -p obloane-vision && tar -xf - -C obloane-vision"
$SSH "arduino-app-cli app restart ~/$APP"
echo "Pe placa: cd ~/obloane-vision && .venv/bin/python vision.py   (feed: http://$BOARD:8000)"
