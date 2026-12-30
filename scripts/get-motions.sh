#!/bin/bash
# get-motions.sh: data/motions.npz made again from the 1,296 recordings it came from (several GB down; the making takes about 1.5 minutes)
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p work/bvh
from=https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master
cat data/cmu/pick.txt data/cmu/more.txt | FROM=$from xargs -P 8 -I{} sh -c 'f=work/bvh/$(basename $1); [ -s $f ] || { curl -sf -m 60 -o $f.part $FROM/$1 && mv $f.part $f; }' _ {}
python3 train/motions.py work/bvh work/motions-again.npz
