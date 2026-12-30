"""Dikişsiz birleştirmeyi doğru cevabı bilinen sanal çekimlerle sınar.

Kullanım: python3 tests/verify_stitch.py STITCH_CLI [KLASÖR] [senaryo ...]
          python3 tests/verify_stitch.py fixtures tests/stitch_fixtures   (cihaz testinin fotoğraflarını üretir)
ELASTIC=1 ortam değişkeni bütün senaryoları BirleşUlan'ın esnek hizalamasıyla çalıştırır.
Gerekenler: numpy, pillow, pillow-heif, opencv-python-headless
"""
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pillow_heif
from PIL import Image

import scene3d

pillow_heif.register_heif_opener()
Image.MAX_IMAGE_PIXELS = None
CLI = Path(sys.argv[1]).resolve()
OUT = Path(sys.argv[2] if len(sys.argv) > 2 else tempfile.mkdtemp())
OUT.mkdir(parents=True, exist_ok=True)


def scene(width, height, seed=1):
    """Yazı, ince çizgi, doku ve düz alan içeren afiş/devre kartı benzeri sahne."""
    rng = np.random.default_rng(seed)
    base = cv2.resize(rng.uniform(150, 235, (6, 8, 3)).astype(np.float32), (width, height), interpolation=cv2.INTER_CUBIC)
    img = np.clip(base, 0, 255).astype(np.uint8)
    for _ in range(width * height // 22000):
        p = (int(rng.integers(width)), int(rng.integers(height)))
        color = tuple(int(v) for v in rng.integers(10, 200, 3))
        kind = rng.integers(4)
        if kind == 0:
            text = "".join(rng.choice(list("ABCDEFGHKLMNPRSTUVYZ0123456789"), 6))
            cv2.putText(img, text, p, cv2.FONT_HERSHEY_SIMPLEX, float(rng.uniform(.5, 2)), color, int(rng.integers(1, 4)), cv2.LINE_AA)
        elif kind == 1:
            q = (p[0] + int(rng.integers(-250, 250)), p[1] + int(rng.integers(-250, 250)))
            cv2.line(img, p, q, color, int(rng.integers(1, 5)), cv2.LINE_AA)
        elif kind == 2:
            cv2.circle(img, p, int(rng.integers(4, 40)), color, int(rng.choice([-1, 2, 3])), cv2.LINE_AA)
        else:
            q = (p[0] + int(rng.integers(10, 90)), p[1] + int(rng.integers(10, 60)))
            cv2.rectangle(img, p, q, color, int(rng.choice([-1, 2])), cv2.LINE_AA)
    grain = cv2.GaussianBlur(rng.normal(0, 1, (height, width)).astype(np.float32), (0, 0), 1.2)
    return np.clip(img + grain[..., None] * 9, 0, 255).astype(np.float32)


def shoot(world, center, size, zoom, tilt, rng, k=(0., 0.), light=0., gain=(1, 1, 1), noise=0.):
    """Sahnenin center çevresini eğik tutulan bir telefon gibi çeker; zoom: foto pikseli / sahne pikseli."""
    w, h = size
    half = np.hypot(w, h) / 2
    y, x = np.mgrid[0:h, 0:w].astype(np.float64)
    dx, dy = (x - (w - 1) / 2) / half, (y - (h - 1) / 2) / half
    ux, uy = dx, dy
    for _ in range(12):  # d = u (1 + k1 r² + k2 r⁴)
        r2 = ux * ux + uy * uy
        f = 1 + k[0] * r2 + k[1] * r2 * r2
        ux, uy = dx / f, dy / f
    ax, ay, az = np.radians(rng.uniform(-tilt, tilt, 3))
    R = (cv2.Rodrigues(np.array([ax, 0, 0]))[0] @ cv2.Rodrigues(np.array([0, ay, 0]))[0] @ cv2.Rodrigues(np.array([0, 0, az]))[0])
    focal = 1.25  # 26 mm eşdeğeri telefon merceği, yarı köşegen cinsinden
    d = np.stack([ux, uy, np.full_like(ux, focal)], -1) @ R.T
    scale = half * focal / zoom
    mx = center[0] + d[..., 0] / d[..., 2] * scale
    my = center[1] + d[..., 1] / d[..., 2] * scale
    img = cv2.remap(world, mx.astype(np.float32), my.astype(np.float32), cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
    img = img * (1 - light * (dx * dx + dy * dy))[..., None] * np.array(gain)
    img += rng.normal(0, 1, img.shape) * noise
    return np.clip(img, 0, 255).astype(np.float32)


def save(img, path, deep=False):
    if deep:
        data = (np.clip(img / 255, 0, 1) * 65535).astype(np.uint16)
        heif = pillow_heif.from_bytes("RGB;16", (img.shape[1], img.shape[0]), data.tobytes())
        heif.save(path, quality=92)
    else:
        Image.fromarray(np.round(img).astype(np.uint8)).save(path, quality=92)


def run(name, photos, area="inner", gpu="off", env=()):
    out = OUT / f"{name}_{gpu}.png"
    env = {**os.environ, **dict(env), "GPU": gpu}
    env.setdefault("EGL_PLATFORM", "surfaceless")
    r = subprocess.run([CLI, out, area, OUT, *photos], capture_output=True, text=True, env=env)
    if r.returncode:
        return None, r.stderr.strip(), None
    v = r.stdout.split()
    info = dict(canvas=(int(v[0]), int(v[1])), area=tuple(map(int, v[2:6])), depth=int(v[6]), error=float(v[7]), time=(v[8], v[9]), gpu_tiles=int(v[11]))
    return out, info, r


def compare(result, world):
    """Sonucu sahneye tek bir homografiyle oturtur; her bölgedeki yerel kaymayı (px) ve ton farkını ölçer."""
    img = cv2.imread(str(result), cv2.IMREAD_COLOR)[..., ::-1].astype(np.float32)
    s = min(1, 2200 / max(img.shape))
    g = lambda a: cv2.cvtColor(np.clip(a, 0, 255).astype(np.uint8), cv2.COLOR_RGB2GRAY)
    small, ref = [cv2.resize(g(a), None, fx=s, fy=s, interpolation=cv2.INTER_AREA) for a in (img, world)]
    sift = cv2.SIFT_create(6000)
    (ka, da), (kb, db) = sift.detectAndCompute(small, None), sift.detectAndCompute(ref, None)
    good = [m for m, n in cv2.BFMatcher().knnMatch(da, db, k=2) if m.distance < .7 * n.distance]
    p = np.float64([ka[m.queryIdx].pt for m in good]); q = np.float64([kb[m.trainIdx].pt for m in good])
    p, q = (p + .5) / s - .5, (q + .5) / s - .5
    H, _ = cv2.findHomography(p, q, cv2.RANSAC, 3)
    h, w = img.shape[:2]
    # Yerel kaymalarla homografiyi bir kez incelt, sonra kalan kaymayı ölç.
    for step in range(3):
        truth = cv2.warpPerspective(world, np.linalg.inv(H), (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101)
        a, b = g(img).astype(np.float32), g(truth).astype(np.float32)
        points, shifts = [], []
        win = cv2.createHanningWindow((96, 96), cv2.CV_32F)
        for y in range(0, h - 96, max(32, h // 40)):
            for x in range(0, w - 96, max(32, w // 40)):
                u, v = a[y:y + 96, x:x + 96], b[y:y + 96, x:x + 96]
                if u.std() < 8:
                    continue
                (sx, sy), quality = cv2.phaseCorrelate(u - u.mean(), v - v.mean(), win)
                if quality > .3:
                    points.append((x + 47.5, y + 47.5)); shifts.append((sx, sy))
        points, shifts = np.float64(points), np.float64(shifts)
        if step < 2:
            target = cv2.perspectiveTransform((points + shifts)[None], H)[0]
            H, _ = cv2.findHomography(points, target, cv2.RANSAC, 2)
    d = np.linalg.norm(shifts, axis=1)
    # Yumuşak ışık farkını ayır (ışık eşitleme mutlak tonu bilemez), kalan ayrıntı farkını ölç.
    diff = img - truth
    smooth = cv2.GaussianBlur(diff, (0, 0), 40)
    # Dikişte ton basamağı olsaydı yumuşak farkın eğimi orada sıçrardı.
    # Işık farkı çarpımsaldır: orana bakılır (200 = orta parlaklık).
    tone = 200 * cv2.GaussianBlur(img + 8, (0, 0), 12) / cv2.GaussianBlur(truth + 8, (0, 0), 12)
    slope = max(np.abs(np.diff(tone, axis=0)).max(), np.abs(np.diff(tone, axis=1)).max())
    sharp = lambda a: cv2.Laplacian(a, cv2.CV_32F).std()
    return dict(n=len(d), median=np.median(d), p99=np.percentile(d, 99), worst=d.max(),
                detail=np.abs(diff - smooth).mean(), slope=slope, sharpness=sharp(a) / sharp(b))


def grid(world, columns, rows, size, zoom, overlap):
    h, w = world.shape[:2]
    fw, fh = size[0] / zoom, size[1] / zoom
    pitch = (fw * (1 - overlap), fh * (1 - overlap))
    return [(w / 2 + (c - (columns - 1) / 2) * pitch[0], h / 2 + (r - (rows - 1) / 2) * pitch[1])
            for r in range(rows) for c in range(columns)]


def scenario(name):
    rng = np.random.default_rng(sum(map(ord, name)))
    size, zoom = (1600, 1200), 1.0
    world = scene(4600, 3600)
    settings = dict(k=(0, 0), light=0, noise=0, tilt=0)
    centers = grid(world, 3, 2, size, zoom, .38)
    gains = np.ones((6, 3))
    zooms = np.ones(6)
    deep = False
    if name == "ideal":
        pass
    elif name == "el":  # elde çekim: eğim, uzaklık, pozlama, beyaz dengesi, gürültü, köşe kararması
        settings = dict(k=(0, 0), light=.25, noise=2, tilt=5)
        gains = rng.uniform(.8, 1.1, (6, 1)) * rng.uniform(.95, 1.05, (6, 3)); zooms = rng.uniform(.92, 1.08, 6)
    elif name == "mercek":  # aynısı + düzeltilmemiş mercek bozulması
        settings = dict(k=(-.035, .008), light=.25, noise=2, tilt=5)
        gains = rng.uniform(.85, 1.1, (6, 1)) * np.ones(3); zooms = rng.uniform(.95, 1.05, 6)
    elif name == "onbit":
        settings = dict(k=(0, 0), light=.1, noise=1, tilt=3); deep = True
        centers = grid(world, 2, 2, size, zoom, .4)
    elif name == "karisik":  # sıra karışık, biri dikey tutulmuş
        settings = dict(k=(0, 0), light=.15, noise=1, tilt=4)
        centers = [centers[i] for i in (4, 0, 5, 2, 1, 3)]
    centers = [(x + rng.uniform(-40, 40), y + rng.uniform(-40, 40)) if settings["tilt"] else (round(x), round(y)) for x, y in centers]
    photos = []
    for i, c in enumerate(centers):
        s = size[::-1] if name == "karisik" and i == 3 else size
        path = OUT / f"{name}_{i}.heic"
        save(shoot(world, c, s, zooms[i], settings["tilt"], rng, settings["k"], settings["light"], gains[i], settings["noise"]), path, deep)
        photos.append(path)
    out, info, _ = run(name, photos)
    if out is None:
        return name, False, info
    m = compare(out, world)
    # Aynı görsel GPU'da: CPU sonucuyla örtüşmeli.
    other, gpu, _ = run(name, photos, gpu="only")
    if other is None:
        return name, False, gpu
    if gpu["gpu_tiles"]:
        a, b = [cv2.imread(str(f), cv2.IMREAD_UNCHANGED).astype(np.float64) / (257 if deep else 1) for f in (out, other)]
        m["gpu_diff"] = np.abs(a - b).mean()
    else:
        print("UYARI  GPU yolu bu makinede sınanamadı")
    ok = m["n"] > 200 and m["p99"] < .6 and m["worst"] < 1.2 and m["slope"] < .6 and m.get("gpu_diff", 0) < .05 and info["depth"] == (16 if deep else 8)
    return name, ok, f"{info} " + " ".join(f"{k}={v:.3f}" if isinstance(v, float) or hasattr(v, "dtype") else f"{k}={v}" for k, v in m.items())


def cuts(result, photos):
    """Kesik ya da çift görünen yerlerin yüzdesi: sonuçtaki her yama en az bir fotoğrafta kesintisiz bulunmalı.

    Yumuşak bükülme serbesttir, kopukluk değildir.
    """
    g = cv2.imread(str(result), 0)
    k = min(1, 1600 / max(g.shape))
    g = cv2.resize(g, None, fx=k, fy=k, interpolation=cv2.INTER_AREA)
    h, w = g.shape
    f, best = g.astype(np.float32), np.full((h, w), -1, np.float32)
    local = lambda a: cv2.GaussianBlur(a, (0, 0), 7)
    mean = local(f)
    variance = local(f * f) - mean * mean
    sift = cv2.SIFT_create(5000)
    keys, features = sift.detectAndCompute(g, None)
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    for photo in photos:
        a = np.array(Image.open(photo).convert("L"))
        s = min(1, 1600 / max(a.shape))
        a = cv2.resize(a, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)
        kp, dp = sift.detectAndCompute(a, None)
        good = [m for m, n in cv2.BFMatcher().knnMatch(features, dp, k=2) if m.distance < .7 * n.distance]
        H, _ = cv2.findHomography(np.float32([keys[m.queryIdx].pt for m in good]), np.float32([kp[m.trainIdx].pt for m in good]), cv2.RANSAC, 8)
        back = cv2.WARP_INVERSE_MAP
        near = cv2.warpPerspective(a, H, (w, h), flags=cv2.INTER_LINEAR | back)
        inside = cv2.warpPerspective(np.full_like(a, 255), H, (w, h), flags=cv2.INTER_NEAREST | back)
        dis = cv2.DISOpticalFlow_create(cv2.DISOPTICAL_FLOW_PRESET_MEDIUM)
        dis.setFinestScale(0)
        flow = dis.calc(g, near, None)
        flow = cv2.GaussianBlur(np.dstack([cv2.medianBlur(flow[..., c], 5) for c in (0, 1)]), (0, 0), 6)
        t = cv2.remap(near, x + flow[..., 0], y + flow[..., 1], cv2.INTER_LINEAR).astype(np.float32)
        ok = cv2.remap(inside, x + flow[..., 0], y + flow[..., 1], cv2.INTER_NEAREST)
        m = local(t)
        match = (local(f * t) - mean * m) / np.sqrt((variance + 4) * (np.maximum(local(t * t) - m * m, 0) + 4))
        match[cv2.erode(ok, np.ones((25, 25))) == 0] = -1
        best = np.maximum(best, match)
    seen = (best > -1) & (variance > 60)
    return 100 * (seen & (best < .75)).sum() / seen.sum()


def depth(name):
    """Derinlikli masa üstü: esnek hizalama (BirleşUlan) kopukluk bırakmamalı, GPU aynı sonucu vermeli."""
    photos = []
    for i, shot in enumerate(scene3d.series((900, 1200), 2, 13., 9)):
        photos.append(OUT / f"{name}_{i}.heic")
        save(shot, photos[-1])
    env = {"ELASTIC": "1"}
    out, info, _ = run(name, photos, env=env)
    if out is None:
        return name, False, info
    elastic = cuts(out, photos)
    other, gpu, _ = run(name, photos, gpu="only", env=env)
    difference = np.abs(cv2.imread(str(out)).astype(float) - cv2.imread(str(other)).astype(float)).mean()
    return name, elastic < .6 and difference < .05, f"{info} kesik=%{elastic:.2f} gpu_diff={difference:.3f} gpu_tiles={gpu['gpu_tiles']}"


def failures(name):
    rng = np.random.default_rng(5)
    a, b = scene(1500, 1100, 7), scene(1500, 1100, 8)
    shots = [(a, (500, 550)), (a, (900, 550)), (b, (750, 550))]
    photos = []
    for i, (world, c) in enumerate(shots):
        photos.append(OUT / f"{name}_{i}.heic")
        save(shoot(world, c, (1000, 800), 1, 0, rng), photos[-1])
    out, message, _ = run(name, photos)
    return name, message == "HATA 7 2", str(message)


if __name__ == "__main__" and sys.argv[1] == "fixtures":
    rng, world = np.random.default_rng(4), scene(1700, 900, 11)
    for i, x in enumerate((420, 850, 1280)):
        photo = shoot(world, (x, 450), (800, 600), rng.uniform(.97, 1.03), 3, rng, light=.15, noise=1)
        save(photo, OUT / f"part{i}.heic")
    for i, photo in enumerate(scene3d.series((900, 1200), 2, 13., 9)):
        save(photo, OUT / f"depth{i}.heic")
elif __name__ == "__main__":
    names = sys.argv[3:] or ["ideal", "el", "mercek", "onbit", "karisik", "ortusmeyen", "derinlik"]
    with ThreadPoolExecutor(2) as pool:
        results = list(pool.map(lambda n: {"ortusmeyen": failures, "derinlik": depth}.get(n, scenario)(n), names))
    for name, ok, text in results:
        print("GEÇTİ " if ok else "KALDI ", name, text)
    sys.exit(not all(ok for _, ok, _ in results))
