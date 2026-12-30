#!/bin/bash
# check.sh: does it all work on this computer? The network, training on from the newest checkpoint, and exporting. A few minutes; changes nothing of yours
set -euo pipefail
cd "$(dirname "$0")/.."; w=work/check; rm -rf $w; mkdir -p $w; trap 'rm -rf work/check' EXIT
python3 train/check.py models/kinect-body.onnx
gh release download v1 -R headstash/kinect-body-network -p checkpoint-19286.pt -O $w/last.pt
ln -s ../../data/motions.npz $w/motions.npz
OMP_NUM_THREADS=${OMP_NUM_THREADS:-2} python3 train/train.py $w --minutes 1 --batch 16 --workers 2 "$@" | tee $w/log
grep -q "^at step" $w/log && ! grep -q "^at step 19286" $w/log || { echo "it didn't train"; exit 1; }
python3 train/export.py $w $w/again.onnx
python3 train/check.py $w/again.onnx
echo ALL WELL
