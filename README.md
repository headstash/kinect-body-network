# Kinect body network

**A small neural network that finds 25 body joints in a Kinect v2 depth picture, trained entirely on synthetic people.**

![Three characters moving, each with the network's skeleton drawn on their depth picture](pictures/clips.gif)

*The network on characters and motions it never trained on. Each picture is answered by itself, with no smoothing. The
person's left is orange, their right is blue.*

Microsoft's Kinect skeletons came from closed, Windows-only software. This is an open replacement for the part that finds
the joints. It never saw a real person in training: every picture was a 3D body, posed by motion capture, dressed, and
seen the way the sensor sees. The pictures were made while it trained, and none were stored.

Everything it was trained with is here: the code, the bodies, the motions, the checkpoints and the results.

| | |
|---|---|
| Size | 11.1 million parameters, a 43 MB ONNX file |
| Input | 2 × 192 × 192: one person cut out of the depth picture |
| Output | 25 joints in 3D, and how far off it expects each one to be |
| Speed | 8–12 ms a picture (ONNX Runtime on WebGPU, RTX 2070 SUPER) |
| Training | 19,286 steps, about 1.85 million synthetic people, on that same card |

## From a body to an answer

![Five steps: a synthetic person, their true joints, the same through the sensor, the cut-out, and the network's answer](pictures/steps.webp)

The grey circles are how far off the network thinks it may be. Here the sensor lost the right forearm, so the network
guesses it, and says it is unsure.

```mermaid
flowchart LR
    A[Depth picture<br/>512 × 424] --> B[Find the person,<br/>cut them out by depth]
    B --> C[2.6 m square around them<br/>192 × 192, depth + mask]
    C --> D[The network]
    D --> E[25 joints in 3D]
    D --> F[Expected error<br/>of each joint]
    E --> G[Your filter]
    F --> G
    G --> H[A steady skeleton]
```

This repo is the two boxes in the middle. Finding the person and smoothing the skeleton are up to you.

## The synthetic people

![Twenty-one synthetic people in different poses, half of them with their joints drawn](pictures/people.webp)

*Drawn three times sharper than the sensor sees. Skeletons are drawn on every second one.*

No two are the same. Each gets:

- **A body:** a man or a woman, the shape changed by 23 sliders such as muscle, weight and age
- **A pose:** one of 52,768 from motion capture, half of them mirrored, with the limbs moved a little more
- **Hands in front**, for about one in seven: crossed arms, a phone, a drink
- **Clothes, hair and coats**, made by pushing the skin outwards in folds
- **A place:** 1.2 to 4.3 m away, the sensor anywhere from 0.4 to 2.2 m up

![One pose on seven different bodies](pictures/bodies.webp)

*Nearly the same pose, seven bodies.*

### Then they are spoiled

![The same person twelve times, with noise, holes and parts missing](pictures/damage.webp)

A real sensor never gives a clean cut-out, so the network never trains on one. The first is untouched. The rest are the
worst of 60 tries: sensor noise, pixels with no depth, legs behind a table, a hand that went missing, someone half out of sight.

## Watching it learn

![Three people at steps 0, 86, 390, 8,148 and 19,286, beside the truth](pictures/learning.webp)

*Three people doing motions it never trained on. Steps 0 to 390 are from a short second run, made for this picture. The
last two are checkpoints of the real one.*

After 86 steps it has a standing person, with left and right mixed up. After 390 it knows left from right. The rest of the
training goes into arms and hands.

![The error falling from 108 mm at step 500 to 46 mm at step 19,000](pictures/error.webp)

The jump at step 3,500 is where we made the people harder: 1,100 more motion recordings and more damage.

```mermaid
flowchart LR
    M[(Motion capture<br/>52,768 poses)] --> P
    B[(Two bodies<br/>23 sliders)] --> P
    P[Make a person<br/>and draw their depth] --> D[Spoil it]
    D --> N[Network]
    N --> L{How far off?}
    P -- true joints --> L
    L -- adjust --> N
```

The processor makes the people, 250–490 a second, while the graphics card learns from them.

### A bug worth a picture

![Four people with green dots on their joints and red dots scattered far around them](pictures/scattered.webp)

*Green is the truth, red is the network.* In an early test the training log said about 190 mm, yet the saved network threw
joints across the room. Its weights were fine. Batch normalisation keeps running averages of what passes through, and
those lagged behind weights that were changing fast. Measuring the averages again before each save took the error from 728
to 159 mm, with no more training. That is `settle` in `train/train.py`.

## Inside the network

```mermaid
flowchart TB
    I[Depth + mask<br/>2 × 192 × 192] --> S[96 × 96<br/>32 maps] --> A[48 × 48<br/>64 maps] --> B[24 × 24<br/>128 maps] --> C[12 × 12<br/>256 maps] --> D[6 × 6<br/>384 maps]
    D --> U1[12 × 12] --> U2[24 × 24<br/>every place votes]
    C --> U1
    B --> U2
    U2 --> J[25 joints]
    D --> E[Expected errors]
```

![The strongest maps at each level, from a clear body to coarse blocks](pictures/inside.webp)

*Nine of the strongest maps at each level, for one person. The body is still plain to see at the top. By the bottom, each
block stands for a whole part of it.*

**Every place gets a vote.** Each cell of the 24 × 24 grid says where it thinks each joint is, and how much to listen to
it. The answer is the weighted mean. The idea comes from A2J.

![Where the votes for the head, wrists, a knee and an ankle come from](pictures/votes.webp)

*Orange is who gets listened to; the white dot is the answer. It often listens to places beside the joint, not on it. That
is how it can place a joint it can't see.*

**It knows when it is lost.** It also learns to predict its own error. A filter can then trust a joint less when that is high.

![A person bent double: the answer is wrong, and the circles of doubt cover all of it](pictures/unsure.webp)

*Bent double, seen from the front. It is 137 mm off, and the circles say so.*

## How good it is

![A body with a circle on each joint as big as its error: small on the trunk, large on the hands](pictures/joints.webp)

The trunk and head are within about 2 cm and the hands are hardest: a hand is only about 14 pixels wide in the cut-out.
These are people wholly in the picture. The training log's test, which also has people partly out of it, gives 46–47 mm.

We also put it into a full tracker, in place of a 2D pose model for photos with depth read at its points. The tracker's own
filter was improved at the same time, and part of the steadiness is from that.

![Error and shake on seven test clips, before and with the network](pictures/before-after.webp)

*Shake is how much the error changes from picture to picture, so real movement isn't counted.*

<details>
<summary>The numbers</summary>

Error / shake, in mm, with the network at step 17,953:

| Clip | Before the network | With it |
|---|---|---|
| standing | 95 / 2.8 | 54 / 0.9 |
| near (1.4 m) | 155 / 47 | 82 / 1.3 |
| turning | 196 / 62 | 79 / 3.2 |
| walking | 153 / 55 | 67 / 14 |
| far (4 m) | 180 / 85 | 70 / 15 |
| side-on | 207 / 100 | 98 / 17 |
| samba | 282 / 214 | 134 / 30 |

Mean error on motions kept out of the training, by step:

| Step | 500 | 1000 | 2000 | 3500 | 4000 | 6000 | 8000 | 10000 | 12000 | 15000 | 18000 | 19000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| mm | 108 | 86 | 71 | 61 | 75 | 63 | 58 | 55 | 51 | 48 | 46 | 46 |

</details>

![A character walking, with a skeleton on them and the tracker's speed in the corner](pictures/live.webp)

*In the tracker, playing a test clip as if it came from the sensor.*

### What we don't know yet

- **Real people are not measured.** One person tried it on a real Kinect v2 and found it good. That is all.
- **Close up it is unsure.** At about 1 m from a real sensor it expected 135–208 mm of error, against 41 mm on a test clip.
- **Not tried:** two people at once, and sitting.
- **Fingers:** it gives a hand tip and a thumb, not separate fingers.

## Use it

```bash
python3 -m venv venv && . venv/bin/activate
pip install -r requirements.txt
```

The network runs on Linux, Windows and Mac. You don't need a Kinect to try it.

You need a depth picture in millimetres and a mask of which pixels are the person:

```python
import sys; sys.path.insert(0, 'train')
import onnxruntime
from crop import crop, from_crop

net = onnxruntime.InferenceSession('models/kinect-body.onnx')
f = 365.5                                  # the depth camera's focal length, in pixels
picture, where = crop(depth_mm, mask, f)   # both 424 x 512; crop gives None if there are too few pixels
joints, errors = net.run(None, {'picture': picture[None]})
joints = from_crop(joints[0], where, f)    # 25 x (x, y, z), metres: x to the sensor's left, y up, z away
```

`errors[0]` is how far off it expects each joint to be, in metres. The joints are in the Kinect SDK's order, and the
picture must be the true view, not a mirror image. If you write the cutting out in another language, copy `train/crop.py`
exactly.

## Train it

You need Python 3.12 and [`gh`](https://cli.github.com) for the downloads. No Kinect: the people are synthetic.

| | |
|---|---|
| Linux with an NVIDIA card | What we trained on. Uses about 1.3 GB of the card's memory |
| Mac with Apple Silicon | Trains on the Mac's own graphics |
| Intel Mac | Good for using the network. Training works but takes many seconds a step. It gets older versions of PyTorch and ONNX Runtime, the last ones made for it |

`scripts/check.sh` tries all of it on your computer in a few minutes. GitHub runs it on Linux and both kinds of Mac after
every change.

```bash
scripts/get-checkpoint.sh     # the newest, step 19,286. Skip it to start from nothing
scripts/train.sh 10           # 10 minutes, then it saves work/last.pt
python3 train/export.py work my-network.onnx
```

It saves only when it ends: when the minutes are over, or on `kill -TERM` to `train.py`. Ctrl+C loses that run. Every 500
steps it prints the error on motions kept out of the training (CMU's subjects 6, 15, 60, 80, 113 and 131). The learning rate
falls to almost nothing by step 24,000; to go further, pass a larger `--total`.

The test clips aren't included, because they are made from Mixamo's characters. You can render your own with `clips/`, then
score the network on them, on the processor:

```bash
python3 train/score_clips.py work my-clip.clip
```

## What is where

| | |
|---|---|
| `models/` | The trained network (step 17,953), also in the release |
| `train/` | `train.py` trains, `people.py` makes the people, `motions.py` reads motion capture, `crop.py` cuts out, `export.py` writes ONNX, `check.py` tries it on synthetic people, `score_clips.py` and `answers.py` try it on clips |
| `data/motions.npz` | The poses. `scripts/get-motions.sh` makes them again from the recordings listed in `data/cmu/` |
| `data/bodies/` | The two bodies. `make/build.sh` makes them again in Blender (we used 5.2.5), with MPFB 2.0.18's add-on zip beside it |
| `clips/` | The three.js scene and the script the test clips were made with |
| `pictures/` | This page's pictures. `make.py` draws nearly all of them from the real data |
| `results/` | The training log, and the scores on the clips |
| [Release `v1`](../../releases/tag/v1) | The trained network, two checkpoints to train on from, and the poses used up to step 3,500 |

## Sources

- **Bodies:** [MPFB](https://static.makehumancommunity.org/mpfb.html), with MakeHuman's data (CC0).
- **Motions:** the data used in this project was obtained from [mocap.cs.cmu.edu](http://mocap.cs.cmu.edu). The database
  was created with funding from NSF EIA-0196217. The BVH files are Bruce Hahne's conversion, from
  [this copy](https://github.com/una-dinosauria/cmu-mocap).
- **Test clips:** three.js's example characters, some with Mixamo motions. Used only for testing, and not included.

Papers this builds on:

- Shotton et al. 2013, *Efficient Human Pose Estimation from Single Depth Images*. How Microsoft's tracker learned from synthetic people
- Martínez-González et al. 2018, *Real-time Convolutional Networks for Depth-based Human Pose Estimation*
- Xiong et al. 2019, *A2J: Anchor-to-Joint Regression Network for 3D Articulated Pose Estimation from a Single Depth Image*
- Zeng et al. 2022, *SmoothNet: A Plug-and-Play Network for Refining Human Poses in Videos*
- Hewitt et al. 2024, *Look Ma, no markers: holistic performance capture without the hassle*

## Licence

[MIT](LICENSE) for the code, the trained network and the pictures. The bodies are CC0. The motion data is CMU's, free for
research and commercial use; if you publish work that uses it, credit them as above.
