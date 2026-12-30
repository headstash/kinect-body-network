#!/usr/bin/env python3
"""Trains the depth network on made people, made as it goes (nothing kept on disk).

  train.py <work folder> --minutes 10 [--batch 96] [--workers 8]

Goes on from <work folder>/last.pt; the work folder holds motions.npz. Said
every 500 steps: the loss and the mean joint error on people doing motions
kept out of the training.
"""
import argparse, contextlib, math, os, platform, signal, sys, time
import numpy as np
import torch, torch.nn as nn, torch.nn.functional as TF
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from crop import SIDE, ACROSS, crop, to_crop
import people

HELD_OUT = (6, 15, 60, 80, 113, 131)  # whose motions are only for testing
BODIES = [os.path.expanduser(os.environ.get('KINECT_BODIES', os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + '/data/bodies') + f'/{n}.glb') for n in ('man', 'woman')]


class Block(nn.Module):
    def __init__(self, a, b, stride=1):
        super().__init__()
        self.f = nn.Sequential(nn.Conv2d(a, b, 3, stride, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(True), nn.Conv2d(b, b, 3, 1, 1, bias=False), nn.BatchNorm2d(b))
        self.s = nn.Identity() if a == b and stride == 1 else nn.Sequential(nn.Conv2d(a, b, 1, stride, bias=False), nn.BatchNorm2d(b))

    def forward(self, x):
        return TF.relu(self.f(x) + self.s(x))


class Net(nn.Module):
    """Every place of a 24 x 24 grid says where it thinks each joint is, and how much to listen to it."""
    def __init__(self, joints=25):
        super().__init__()
        self.joints = joints
        self.stem = nn.Sequential(nn.Conv2d(2, 32, 5, 2, 2, bias=False), nn.BatchNorm2d(32), nn.ReLU(True))
        self.a = nn.Sequential(Block(32, 64, 2), Block(64, 64))
        self.b = nn.Sequential(Block(64, 128, 2), Block(128, 128), Block(128, 128))
        self.c = nn.Sequential(Block(128, 256, 2), Block(256, 256), Block(256, 256))
        self.d = nn.Sequential(Block(256, 384, 2), Block(384, 384))
        self.up1, self.up2 = nn.Conv2d(384, 256, 1), nn.Conv2d(256, 128, 1)
        self.m1, self.m2 = Block(256, 256), Block(128, 192)
        self.out = nn.Conv2d(192, joints * 4, 1)
        self.sure = nn.Linear(384, joints)
        g = (torch.arange(24) + .5) / 12 - 1
        self.register_buffer('grid', torch.stack([g.repeat(24), g.repeat_interleave(24), torch.zeros(576)], 0)[None, None])

    def forward(self, x):
        b = self.b(self.a(self.stem(x)))
        c = self.c(b)
        d = self.d(c)
        y = self.m1(c + TF.interpolate(self.up1(d), scale_factor=2.0, mode='nearest'))
        y = self.m2(b + TF.interpolate(self.up2(y), scale_factor=2.0, mode='nearest'))
        y = self.out(y).reshape(-1, self.joints, 4, 576).float()
        w = y[:, :, :1].softmax(-1)
        at = (w * (y[:, :, 1:] + self.grid)).sum(-1)
        around = (w * self.grid[:, :, :2]).sum(-1)
        return at, self.sure(d.mean((2, 3))).float(), around  # joints as crop.to_crop's; log of the error expected (m)


def damage(inv, person, J, floor, height, rng):
    """The cut-out as it will really be: holes, parts missing, something of the room left on."""
    H, W = inv.shape
    mm = np.where(person, 1000 / np.maximum(inv, 1e-6), 0).astype(np.float32)
    if not person.any():
        return mm.astype(np.uint16), person
    ys, xs = np.nonzero(person)
    y0, y1, x0, x1 = ys.min(), ys.max(), xs.min(), xs.max()
    if rng.random() < .15:  # a table, a DJ booth, someone's back: from below, or from a side
        if rng.random() < .7:
            mm[int(rng.uniform(y0 + (y1 - y0) * .45, y1)):] = 0
        else:
            c = int(rng.uniform(x0, x1))
            mm[:, (slice(0, c) if c < (x0 + x1) / 2 else slice(c, W))] = 0
    if rng.random() < .25:  # a hand or foot that didn't come along
        j = J[rng.choice([6, 7, 10, 11, 14, 18, 3])]
        u, v, r = W / 2 - j[0] / j[2] * 365.5, H / 2 - j[1] / j[2] * 365.5, rng.uniform(.06, .18) * 365.5 / j[2]
        yy, xx = np.ogrid[:H, :W]
        mm[(xx - u) ** 2 + (yy - v) ** 2 < r * r] = 0
    left = None
    if rng.random() < .2:  # furniture, a neighbour's arm
        w, h = rng.uniform(.05, .35, 2) * 365.5 / J[0, 2]
        k = rng.integers(len(xs))
        a, b = int(ys[k] - h * rng.random()), int(xs[k] - w * rng.random())
        left = np.zeros_like(person)
        left[max(a, 0):max(int(a + h), 0), max(b, 0):max(int(b + w), 0)] = True
        left &= mm == 0
        mm[left] = mm[ys[k], xs[k]] + rng.uniform(-60, 150)
    # The feet's soles go with the floor.
    yy, xx = np.nonzero(mm)
    z = mm[yy, xx] / 1000
    up = floor[0] * (W / 2 - xx - .5) / 365.5 * z + floor[1] * (H / 2 - yy - .5) / 365.5 * z + floor[2] * z + height
    low = up < rng.uniform(.02, .07)
    mm[yy[low], xx[low]] = 0
    got = people.sensor_faults(mm, rng)
    return got, got > 0


class Made(torch.utils.data.IterableDataset):
    def __init__(self, work, batch, seed, held=False):
        self.work, self.batch, self.seed, self.held = work, batch, seed, held

    def __iter__(self):
        info = torch.utils.data.get_worker_info()
        rng = np.random.default_rng([self.seed, info.id if info else 0])
        every = np.unique(np.load(self.work + '/motions.npz')['whose'])
        P = people.People(BODIES, self.work + '/motions.npz', [w for w in every if (w in HELD_OUT) == self.held])
        while True:
            X, Y = np.empty((self.batch, 2, SIDE, SIDE), np.float32), np.empty((self.batch, 25, 3), np.float32)
            n = 0
            while n < self.batch:
                inv, person, J, floor, height = P.one(rng)
                got = crop(*damage(inv, person, J, floor, height, rng), 365.5) if person.sum() > 600 else None
                if got is None:
                    continue
                X[n], Y[n] = got[0], to_crop(J, got[1], 365.5)
                n += 1
            yield torch.from_numpy(X), torch.from_numpy(Y)


METRES = torch.tensor([ACROSS / 2, ACROSS / 2, 1.])


def off(at, y):
    return (at - y) * METRES.to(y.device)


def best_device():
    if torch.cuda.is_available():
        return 'cuda'
    # An Intel Mac's graphics card says it is there too, but PyTorch no longer looks after it.
    return 'mps' if torch.backends.mps.is_available() and platform.machine() == 'arm64' else 'cpu'


def half(device):
    """Half precision, where it is well tried: NVIDIA's cards."""
    return torch.autocast('cuda', torch.float16) if device == 'cuda' else contextlib.nullcontext()


def settle(net, load, device, batches=24):
    """Its norms' means and spreads measured again with the weights as they are: the running ones lag behind and ruin the answers."""
    norms = [m for m in net.modules() if isinstance(m, nn.BatchNorm2d)]
    for m in norms:
        m.reset_running_stats()
        m.momentum = None  # a plain mean
    net.train()
    with torch.no_grad(), half(device):
        for _ in range(batches):
            net(next(load)[0].to(device, non_blocking=True))
    net.eval()


if __name__ == '__main__':
    a = argparse.ArgumentParser()
    a.add_argument('work'), a.add_argument('--minutes', type=float, default=10), a.add_argument('--batch', type=int, default=96)
    a.add_argument('--workers', type=int, default=min(8, os.cpu_count())), a.add_argument('--total', type=int, default=24000), a.add_argument('--lr', type=float, default=1.2e-3)
    a.add_argument('--device', default=best_device(), help='cuda, mps (Apple Silicon) or cpu')
    a = a.parse_args()
    device, cuda = a.device, a.device == 'cuda'
    began = time.time()
    torch.backends.cudnn.benchmark = True
    if cuda:
        torch.cuda.set_per_process_memory_fraction(.6)
    net = Net().to(device)
    kept = Net().to(device).eval()  # the slow average of the weights: what is used
    opt = torch.optim.AdamW(net.parameters(), a.lr, weight_decay=.02)
    scale = torch.cuda.amp.GradScaler(enabled=cuda) if not hasattr(torch.amp, 'GradScaler') else torch.amp.GradScaler(enabled=cuda)
    step, last = 0, a.work + '/last.pt'
    if os.path.exists(last):
        s = torch.load(last, map_location=device)
        net.load_state_dict(s['net']), kept.load_state_dict(s['kept']), opt.load_state_dict(s['opt'])
        if cuda and s['scale']:  # empty from a computer without one
            scale.load_state_dict(s['scale'])
        step = s['step']
    else:
        kept.load_state_dict(net.state_dict())
    print(sum(p.numel() for p in net.parameters()) / 1e6, 'M numbers, from step', step, 'on', device, flush=True)
    load = iter(torch.utils.data.DataLoader(Made(a.work, a.batch, step + 1), None, num_workers=a.workers, pin_memory=cuda, prefetch_factor=3))
    test = [b for b, _ in zip(iter(Made(a.work, 128, 7, held=True)), range(4))]
    first = step
    stop = []  # asked to let go of the GPU: what is learnt so far is saved
    signal.signal(signal.SIGTERM, lambda *_: stop.append(1))
    while step < a.total and time.time() - began < a.minutes * 60 and not stop:
        for g in opt.param_groups:
            g['lr'] = a.lr * min(1, (step + 1) / 300) * (.02 + .98 * (.5 + .5 * math.cos(math.pi * step / a.total)))
        x, y = (t.to(device, non_blocking=True) for t in next(load))
        with half(device):
            at, sure, around = net(x)
        e = off(at, y)
        far = e.abs().sum(-1)
        # `around`: the places listened to lie about the joint itself (A2J's surrounding loss)
        loss = far.mean() * 4 + TF.smooth_l1_loss(around, y[..., :2].clamp(-1, 1), beta=.1) * .3 + (far.detach() * torch.exp(-sure) + sure).mean() * .1
        opt.zero_grad(set_to_none=True)
        scale.scale(loss).backward()
        scale.unscale_(opt)
        nn.utils.clip_grad_norm_(net.parameters(), 2)
        scale.step(opt), scale.update()
        step += 1
        keep = min(.999, step / (step + 50))
        with torch.no_grad():
            for p, q in zip(kept.state_dict().values(), net.state_dict().values()):
                p.lerp_(q, 1 - keep) if p.is_floating_point() else p.copy_(q)
        if step % 500 == 0:
            settle(kept, load, device)
            with torch.no_grad(), half(device):
                mm = [off(kept(x.to(device))[0], y.to(device)).norm(dim=-1).mean(0) for x, y in test]
            mm = torch.stack(mm).mean(0) * 1000
            print(f'step {step}  loss {loss.item():.3f}  kept-out motions {mm.mean():.0f} mm (shoulders {mm[[4, 8]].mean():.0f}, wrists {mm[[6, 10]].mean():.0f}, ankles {mm[[14, 18]].mean():.0f})  {(step - first) * a.batch / (time.time() - began):.0f} a second', flush=True)
    settle(kept, load, device)
    torch.save({'net': net.state_dict(), 'kept': kept.state_dict(), 'opt': opt.state_dict(), 'scale': scale.state_dict(), 'step': step}, last + '.new')
    os.replace(last + '.new', last), os.sync()
    print('at step', step, *(('peak GPU', torch.cuda.max_memory_allocated() >> 20, 'MB') if cuda else ()), flush=True)
    for w in load._workers:  # they make people for ever; on an Intel Mac waiting for them to stop never ends
        w.kill()
    os._exit(0)
