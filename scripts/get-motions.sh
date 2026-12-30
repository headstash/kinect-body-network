#!/bin/bash
# get-motions.sh: data/motions.npz made again from the 1,296 recordings it came from (several GB down; the making takes about 1.5 minutes)
set -euo pipefail
cd "$(dirname "$0")/.."; mkdir -p work/bvh
from=https://raw.githubusercontent.com/una-dinosauria/cmu-mocap/master
cat data/cmu/pick.txt data/cmu/more.txt | xargs -P 8 -I{} sh -c 'f=work/bvh/$(basename {}); [ -s $f ] || { curl -sf -m 60 -o $f.part '$from'/{} && mv $f.part $f; }'
python3 train/motions.py work/bvh work/motions-again.npz
