#!/usr/bin/env python3
"""The pictures of main.js as a clip with the true joints in it.

  make_clip.py <folder of PNGs> <what was logged> <out.clip> [--fps 30] [--seed 1]

The pictures have depth in red and green, infrared in blue; the log holds the
"KJ" lines, the true joints of each frame. The sensor's faults are put in:
depth noise growing with distance, no depth at some pixels on an edge, noise in
the infrared picture.

A clip: 8 bytes; the 512 x 424 (x, y) each pixel looks along at 1 m, float32;
then for each frame its number (uint64), seconds (float64), depth (uint16, mm),
infrared (uint8), how many people (int32) and 6 x 25 joints (float32, metres).
score_clips.py's person() reads one.
"""
import argparse, glob, math, os, struct, sys
import numpy as np
from PIL import Image

W, H = 512, 424
p = argparse.ArgumentParser()
p.add_argument('frames'), p.add_argument('log'), p.add_argument('out')
p.add_argument('--fps', type=float, default=30)
p.add_argument('--seed', type=int, default=1)
a = p.parse_args()

files = sorted(glob.glob(os.path.join(a.frames, '*.png')))
joints = [l.split('KJ ', 1)[1].split()[1:] for l in open(a.log, errors='replace') if 'KJ ' in l]
if not files or len(joints) < len(files):
    sys.exit(f'{len(files)} frames, {len(joints)} KJ lines')
joints = joints[-len(files):]  # the lines before are the warm-up's

# The unproject table of the scene's camera (60° top to bottom): x to the
# sensor's left, the picture's left.
ty = math.tan(math.radians(30))
tx = ty * W / H
xy = np.empty((H, W, 2), np.float32)
xy[..., 0] = (1 - (np.arange(W) + 0.5) / W * 2)[None, :] * tx
xy[..., 1] = (1 - (np.arange(H) + 0.5) / H * 2)[:, None] * ty

rng = np.random.default_rng(a.seed)
with open(a.out, 'wb') as out:
    out.write(b'HSKCLIP1')
    out.write(xy.tobytes())
    for i, f in enumerate(files):
        px = np.asarray(Image.open(f).convert('RGB')).astype(np.float32)
        if px.shape[:2] != (H, W):
            sys.exit(f'{f}: render at {W}x{H}')
        mm = px[..., 0] * 256 + px[..., 1]
        # No return on some of the pixels where the depth steps.
        step = np.zeros((H, W), bool)
        step[:, 1:] |= np.abs(mm[:, 1:] - mm[:, :-1]) > 80
        step[:, :-1] |= step[:, 1:]
        step[1:] |= np.abs(mm[1:] - mm[:-1]) > 80
        step[:-1] |= step[1:]
        z = mm / 1000
        noisy = mm + rng.normal(0, 1, mm.shape) * (1 + 0.5 * z * z)
        noisy[(mm == 0) | (step & (rng.random(mm.shape) < 0.7))] = 0
        depth = np.clip(noisy + 0.5, 0, 65535).astype(np.uint16)
        grey = np.clip(px[..., 2] + rng.normal(0, 3, mm.shape) + 0.5, 0, 255).astype(np.uint8)
        body = np.zeros((6, 25, 3), np.float32)
        body[0] = np.array(joints[i], np.float32).reshape(25, 3)
        out.write(struct.pack('=Qd', i + 1, i / a.fps))
        out.write(depth.tobytes()), out.write(grey.tobytes())
        out.write(struct.pack('=i', 1)), out.write(body.tobytes())
print(f'{len(files)} frames in {a.out}')
