#!/bin/sh
# One-time setup ON THE UNO Q (Debian), run from this folder: ./setup_board.sh
# Needs: sudo apt-get install -y python3-venv libgl1   (already done on ShutterIsland)
set -e
cd "$(dirname "$0")"
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install ai-edge-litert opencv-python-headless numpy
.venv/bin/python -c "import cv2, ai_edge_litert; print('OK: opencv', cv2.__version__)"
echo "Gata. Porneste: .venv/bin/python vision.py   (feed: http://$(hostname).local:8000)"
