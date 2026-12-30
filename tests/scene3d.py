"""Derinliği olan bir masa üstünü (örtü, ahşap ıstaka, paket, taşlar) kaydırılan telefonla çeker.

Tek düzleme oturmayan bu çekimler esnek hizalamayı sınar: her nesne kareler arasında farklı miktarda kayar.
"""
import cv2
import numpy as np


def _noise(rng, h, w, sigma, amount):
    n = cv2.GaussianBlur(rng.normal(0, 1, (h, w)).astype(np.float32), (0, 0), sigma)
    return n / n.std() * amount


def cloth(rng, size=3000):
    img = np.full((size, size, 3), 24, np.float32) + _noise(rng, size, size, 1.0, 5)[..., None]
    for k in range(60, size, 230):
        for a in (slice(k, k + 9), slice(k + 14, k + 20)):
            img[a] = 190 + rng.normal(0, 22, img[a].shape)
            img[:, a] = 190 + rng.normal(0, 22, img[:, a].shape)
    return img


def wood(rng, w=2600, h=260):
    grain = cv2.resize(rng.normal(0, 1, (h // 2, w // 40)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    img = np.array([196, 150, 104], np.float32) + (grain * 11 + _noise(rng, h, w, 1.0, 4))[..., None]
    img[h // 3:h // 3 + 5] *= .7
    return img


def package(rng, w=1000, h=520):
    img = np.full((h, w, 3), 236, np.uint8)
    img[:, :230] = (150, 95, 180)
    for _ in range(170):
        c = (int(rng.integers(0, 225)), int(rng.integers(0, h)))
        cv2.circle(img, c, int(rng.integers(5, 20)), tuple(float(v) for v in rng.integers(40, 255, 3)), -1, cv2.LINE_AA)
    for x in range(740, w, 36):
        img[:, x:x + 17] = (165, 105, 190)
    cv2.rectangle(img, (330, 110), (650, 260), (200, 30, 120), -1)
    cv2.putText(img, "Mendil", (350, 215), cv2.FONT_HERSHEY_DUPLEX, 2.6, (255, 255, 255), 6, cv2.LINE_AA)
    cv2.putText(img, "ISLAK MENDIL", (350, 330), cv2.FONT_HERSHEY_SIMPLEX, 1.3, (150, 60, 140), 3, cv2.LINE_AA)
    cv2.putText(img, "DERMATOLOJIK OLARAK TEST EDILMISTIR", (290, 440), cv2.FONT_HERSHEY_SIMPLEX, .66, (40, 40, 40), 2, cv2.LINE_AA)
    return img + _noise(rng, h, w, 1.0, 2)[..., None]


def tile(rng, w=200, h=260):
    return np.array([238, 230, 180], np.float32) + _noise(rng, h, w, 6, 4)[..., None] + _noise(rng, h, w, .8, 2)[..., None]


def faces(seed=3):
    """(köşe, u kenarı, v kenarı, doku) listesi; birim santimetre, z yukarı."""
    rng = np.random.default_rng(seed)
    out = [((-60, -60, 0), (120, 0, 0), (0, 120, 0), cloth(rng))]

    def box(x, y, w, d, h, angle, top, side):
        c, s = np.cos(angle), np.sin(angle)
        u, v, z = np.array([c * w, s * w, 0]), np.array([-s * d, c * d, 0]), np.array([0, 0, h])
        o = np.array([x, y, 0.])
        out.append((o + z, u, v, top))
        for a, b in ((o, u), (o + u, v), (o + v, u), (o, v)):
            out.append((a, b, z, side))

    box(-45, 2, 90, 2.2, 7.5, .04, wood(rng), wood(rng))
    box(-9, -5.5, 20, 6, 4.5, -.03, package(rng), np.full((60, 200, 3), 215, np.float32) + _noise(rng, 60, 200, 1, 8)[..., None])
    for _ in range(45):
        box(rng.uniform(-42, 42), rng.uniform(9, 30), 2.6, 3.6, .9, rng.uniform(0, 3), tile(rng), tile(rng) * .8)
    return out


def photograph(world, position, look, roll, size, rng, focal=.78, gain=1., noise=1.5):
    """position'dan look noktasına bakan kamera; focal: odak uzaklığı / uzun kenar."""
    w, h = size
    p, look = np.array(position, float), np.array(look, float)
    f = look - p; f /= np.linalg.norm(f)
    r = np.cross(f, (0, 0, 1)); r /= np.linalg.norm(r)
    d = np.cross(f, r)
    r, d = np.cos(roll) * r + np.sin(roll) * d, np.cos(roll) * d - np.sin(roll) * r
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    F = focal * max(size)
    X, Y = (x - (w - 1) / 2) / F, (y - (h - 1) / 2) / F
    img = np.full((h, w, 3), 30, np.float32)
    far = np.full((h, w), 1e9, np.float32)
    for o, u, v, texture in world:
        o, u, v = np.array(o, float), np.array(u, float), np.array(v, float)
        # p + t (f + X r + Y d) = o + a u + b v
        M = np.linalg.inv(np.stack([u, v, np.cross(u, v)], 1))
        ray = [M @ k for k in (f, r, d)]
        start = M @ (p - o)
        q = [ray[0][k] + X * ray[1][k] + Y * ray[2][k] for k in range(3)]
        with np.errstate(divide="ignore", invalid="ignore"):
            t = (-start[2] / q[2]).astype(np.float32)
        a, b = start[0] + t * q[0], start[1] + t * q[1]
        hit = (t > 0) & (t < far) & (a >= 0) & (a <= 1) & (b >= 0) & (b <= 1)
        if not hit.any():
            continue
        ys, xs = np.where(hit.any(1))[0], np.where(hit.any(0))[0]
        box = (slice(ys[0], ys[-1] + 1), slice(xs[0], xs[-1] + 1))
        th, tw = texture.shape[:2]
        shrink = max(1., tw / max(1, xs[-1] - xs[0]) / 1.5)
        soft = cv2.GaussianBlur(texture.astype(np.float32), (0, 0), .5 * shrink) if shrink > 1.2 else texture.astype(np.float32)
        color = cv2.remap(soft, (a[box] * (tw - 1)).astype(np.float32), ((1 - b[box]) * (th - 1)).astype(np.float32),
                          cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
        img[box][hit[box]] = color[hit[box]]
        far[box][hit[box]] = t[box][hit[box]]
    img = cv2.GaussianBlur(img, (0, 0), .6) * gain
    return np.clip(img + rng.normal(0, noise, img.shape), 0, 255).astype(np.float32)


def series(size=(1536, 2048), count=2, step=11., seed=5):
    """Telefonu elde yana kaydırarak çekilen `count` kare."""
    rng, world = np.random.default_rng(seed), faces()
    shots = []
    for i in range(count):
        x = (i - (count - 1) / 2) * step
        jitter = rng.uniform(-1, 1, 6)
        shots.append(photograph(world, (x, -30 + jitter[0], 40 + jitter[1]), (x * 1.05 + jitter[2] * .6, 3 + jitter[3] * .6, 0),
                                jitter[4] * .03, size, rng, gain=1 + .06 * jitter[5]))
    return shots
