#!/usr/bin/env python3
"""A trained network on synthetic people doing motions it never trained on, the way a program would run it.

  check.py <network.onnx> [how many, 128]     exit 1 when it is more than 70 mm off
"""
import os, sys, time
import numpy as np, onnxruntime
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import people, train
from crop import crop, from_crop

if __name__ == '__main__':
    motions = os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/data/motions.npz'
    P, rng = people.People(train.BODIES, motions, train.HELD_OUT), np.random.default_rng(3)
    net = onnxruntime.InferenceSession(sys.argv[1], providers=['CPUExecutionProvider'])
    off, took, many = [], [], int(sys.argv[2]) if len(sys.argv) > 2 else 128
    while len(off) < many:
        inv, person, J, floor, height = P.one(rng)
        got = crop(*train.damage(inv, person, J, floor, height, rng), 365.5) if person.sum() > 600 else None
        if got is None:
            continue
        t = time.perf_counter()
        said = net.run(None, {'picture': got[0][None]})[0][0]
        took.append(time.perf_counter() - t)
        off.append(np.linalg.norm(from_crop(said, got[1], 365.5) - J, axis=-1).mean() * 1000)
    print(f'{np.mean(off):.0f} mm off on {many} people, {np.median(took) * 1000:.0f} ms a picture on the processor')
    sys.exit(int(np.mean(off) > 70))
