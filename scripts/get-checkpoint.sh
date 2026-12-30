#!/bin/bash
# get-checkpoint.sh [step]: a checkpoint from this repo's release into work/last.pt, to train on from (19286 the newest; 17953 is models/kinect-body.onnx)
set -euo pipefail
cd "$(dirname "$0")/.."; step=${1:-19286}; mkdir -p work
[ -e work/last.pt ] && { echo "work/last.pt is there already: move it away first"; exit 1; }
gh release download v1 -p "checkpoint-$step.pt" -O work/last.pt; ls -la work/last.pt
