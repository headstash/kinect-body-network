#!/bin/bash
# train.sh [minutes] [more of train.py's options]: trains on from work/last.pt (from nothing when there is none). Ctrl+C loses this run; kill -TERM saves it
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p work; [ -e work/motions.npz ] || ln -s ../data/motions.npz work/motions.npz
minutes=${1:-10}; shift || true
export KINECT_BODIES=$PWD/data/bodies OMP_NUM_THREADS=1
exec python3 train/train.py work --minutes "$minutes" "$@"
