"""Motoru uçtan uca doğrular: HEIC -> birleştirme -> PNG -> özgün piksellerle karşılaştırma.

    cmake -S app/src/main/cpp -B build/host -DCMAKE_BUILD_TYPE=Release -DBUILD_TEST_CLI=ON
    cmake --build build/host --target merge_cli -j
    python3 tests/verify.py build/host/merge_cli [gerçek.heic ...]

Gerçek fotoğraf verilirse (pip install av) FFmpeg'in çözümüyle de karşılaştırılır.
Başka işlemci için komut boşlukla verilebilir: "qemu-aarch64 -L ... merge_cli"
"""
import json
import struct
import subprocess
import sys
import tempfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

CLI = sys.argv[1].split()
DIR = Path(__file__).parent / "fixtures"
META = json.loads((DIR / "expected.json").read_text())
TMP = Path(tempfile.mkdtemp())


def run(*args):
    return subprocess.run([*CLI, *map(str, args)], capture_output=True, text=True, timeout=100)


def original(name):
    m = META[name]
    a = np.fromfile(DIR / f"{name}.rgb", "u1" if m["bits"] == 8 else "<u2")
    return a.reshape(m["height"], m["width"], 3)


def read_png(path):
    """Yazıcıdan bağımsız PNG okuyucu: CRC'leri denetler, 16 biti ve ek parçaları korur."""
    b = path.read_bytes()
    assert b[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, idat, p = {}, [], 8
    while p < len(b):
        n, kind = struct.unpack(">I4s", b[p : p + 8])
        data = b[p + 8 : p + 8 + n]
        assert struct.unpack(">I", b[p + 8 + n : p + 12 + n])[0] == zlib.crc32(kind + data), f"{kind} CRC"
        idat.append(data) if kind == b"IDAT" else chunks.setdefault(kind.decode(), data)
        p += n + 12
    assert kind == b"IEND"
    w, h, depth, colour = struct.unpack(">IIBB", chunks["IHDR"][:10])
    assert colour == 2
    bpp = depth // 8 * 3
    raw = np.frombuffer(zlib.decompress(b"".join(idat)), "u1").reshape(h, w * bpp + 1)
    out = np.zeros((h, w, bpp), "u1")
    up = np.zeros((w, bpp), int)
    for y in range(h):
        f, line = raw[y, 0], raw[y, 1:].reshape(w, bpp).astype(int)
        if f == 0:
            cur = line
        elif f == 1:
            cur = np.cumsum(line, 0) & 255
        elif f == 2:
            cur = (line + up) & 255
        else:
            cur = np.zeros_like(line)
            a = c = np.zeros(bpp, int)
            for x in range(w):
                u = up[x]
                if f == 3:
                    guess = (a + u) >> 1
                else:
                    pa, pb, pc = abs(u - c), abs(a - c), abs(a + u - 2 * c)
                    guess = np.where((pa <= pb) & (pa <= pc), a, np.where(pb <= pc, u, c))
                a = cur[x] = (line[x] + guess) & 255
                c = u
        out[y], up = cur, cur
    px = out if depth == 8 else out.reshape(h, w, 3, 2).copy().view(">u2")[..., 0]
    return px, depth, chunks


def merge(names, direction, align="center", background=(255, 255, 255), sizes=None):
    sizes = sizes or [(META[n]["width"], META[n]["height"]) for n in names]
    across = direction == "horizontal"
    cross = max(s[1 if across else 0] for s in sizes)
    pos, args, places = 0, [], []
    for n, (w, h) in zip(names, sizes):
        free = cross - (h if across else w)
        off = {"start": 0, "center": free // 2, "end": free}[align]
        x, y = (pos, off) if across else (off, pos)
        places.append((x, y, w, h))
        args += [DIR / f"{n}.heic", x, y, w, h]
        pos += w if across else h
    size = (pos, cross) if across else (cross, pos)
    out = TMP / f"{'-'.join(names)}-{direction}-{align}-{background[0]}-{size[0]}.png"
    r = run("merge", out, *size, *background, *args)
    assert r.returncode == 0, r.stderr
    px, depth, chunks = read_png(out)
    assert px.shape == (size[1], size[0], 3)
    return px, depth, chunks, places


def check_exact(names, direction, align="center"):
    px, depth, _, places = merge(names, direction, align)
    assert depth == (16 if any(META[n]["bits"] > 8 for n in names) else 8)
    covered = np.zeros(px.shape[:2], bool)
    for n, (x, y, w, h) in zip(names, places):
        region = px[y : y + h, x : x + w].astype(int)
        if depth == 16:  # tam ölçekten kaynağın bit derinliğine geri dön
            full = 2 ** META[n]["bits"] - 1
            region = (region * full + 32767) // 65535
        assert np.array_equal(region, original(n)), f"{n}: {(region != original(n)).sum()} değer farklı"
        covered[y : y + h, x : x + w] = True
    assert (px[~covered] == (65535 if depth == 16 else 255)).all(), "boşluk rengi"


def check_metadata():
    _, _, chunks, _ = merge(["a", "a"], "horizontal")
    icc = zlib.decompress(chunks["iCCP"][5:])
    assert icc[36:40] == b"acsp" and icc in (DIR / "a.heic").read_bytes(), "ICC profili değişmiş"
    _, _, chunks, _ = merge(["deep", "b"], "horizontal")
    assert chunks["sBIT"] == bytes([10, 10, 10]) and "sRGB" in chunks


def check_background():
    px, _, _, _ = merge(["b", "small"], "horizontal", "start", (10, 20, 30))
    assert (px[48:, 90:] == (10, 20, 30)).all()


def check_enlarge():
    px, _, _, _ = merge(["b", "small"], "horizontal", sizes=[(90, 120), (160, 120)])
    assert np.array_equal(px[:, :90], original("b")), "büyütülmeyen fotoğraf değişmiş"
    from PIL import Image
    # Kanallar kayan noktalı karşılaştırılır: Pillow'un 8 bitlik kipi iki geçiş arasında kırpma yapar.
    want = np.stack([np.asarray(Image.fromarray(c.astype("f4")).resize((160, 120), Image.LANCZOS))
                     for c in np.moveaxis(original("small"), 2, 0)], -1).clip(0, 255)
    inner = np.s_[8:-8, 8:-8]  # görsel kenarında iki kütüphanenin sınır kuralı farklıdır
    assert abs(px[:, 90:].astype(float) - want)[inner].max() <= 0.51, "Lanczos sonucu Pillow'dan uzak"


def check_errors():
    def code(data):
        f = TMP / f"bad{len(data)}"
        f.write_bytes(data)
        return run("info", f).returncode
    whole = (DIR / "b.heic").read_bytes()
    assert code(b"\xff\xd8\xff\xe0" + b"0" * 20) == 12
    assert code(b"") == 11 and code(b"\x89PNG\r\n\x1a\n" + b"0" * 30) == 11
    assert code(whole[:600]) == 13 and code(whole[: len(whole) // 2]) == 13


def check_real(path):
    """Gerçek fotoğraf: parlaklık FFmpeg'inkiyle yalnızca RGB yuvarlaması kadar ayrışabilir."""
    import av
    info = run("info", path)
    assert info.returncode == 0, info.stderr
    w, h, bits = map(int, info.stdout.split()[:3])
    out = TMP / (Path(path).name + ".ppm")
    r = subprocess.run([*CLI, "raw", str(path), str(out)], capture_output=True, text=True, timeout=100)
    assert r.returncode == 0, r.stderr
    rgb = np.fromfile(out, "u1" if bits == 8 else "<u2").reshape(h, w, 3)
    # Dosyada küçük resim ve derinlik akışları da bulunur; görseli tam kaplayan karo takımı aranır.
    groups = {}
    for s in av.open(str(path)).streams.video:
        groups.setdefault((s.codec_context.width, s.codec_context.height), []).append(s.index)
    best = None
    for (tw, th), streams, turned in ((k, v, t) for k, v in groups.items() for t in (False, True)):
        W, H = (h, w) if turned else (w, h)
        cols, rows = -(-W // tw), -(-H // th)
        if cols * rows > len(streams):
            continue
        Y = np.zeros((rows * th, cols * tw), int)
        for n in range(cols * rows):
            c = av.open(str(path))
            f = next(f for p in c.demux(c.streams[streams[n]]) for f in p.decode())
            q = f.planes[0]
            a = np.frombuffer(q, "u1" if bits == 8 else "<u2").reshape(q.height, -1)[:th, :tw]
            Y[n // cols * th : n // cols * th + th, n % cols * tw : n % cols * tw + tw] = a
        Y = Y[:H, :W]
        kr, kb = {1: (0.2126, 0.0722), 9: (0.2627, 0.0593)}.get(f.colorspace, (0.299, 0.114))
        full = 2**bits - 1
        luma = Y.astype(float) if f.color_range == 2 else (Y - (16 << (bits - 8))) * full / (219 << (bits - 8))
        for k in (1, 3) if turned else (0, 2):
            v = np.rot90(luma, k)
            got = rgb.astype(np.float32) @ np.array([kr, 1 - kr - kb, kb], np.float32)
            inside = ((rgb > 0) & (rgb < full)).all(-1)
            d = np.abs(got - v)[inside]
            if best is None or d.max() < best[0]:
                best = (float(d.max()), float(d.mean()))
    assert best, "FFmpeg akışlarında ana fotoğraf bulunamadı"
    print(f"    {Path(path).name}: {w}x{h} {bits} bit, FFmpeg'e göre parlaklık farkı en çok {best[0]:.2f}, ortalama {best[1]:.2f} seviye")
    assert best[0] <= 1.01, "FFmpeg ile uyuşmuyor"


ALL = ["a", "b", "rotated", "small"]
CASES = [(f"8 bit {d}/{a}: birebir", check_exact, (ALL, d, a))
         for d in ("horizontal", "vertical") for a in ("start", "center", "end")]
CASES += [(f"10+8 bit {d}: birebir", check_exact, (["deep", "b", "rotated"], d)) for d in ("horizontal", "vertical")]
CASES += [("renk profili ve bit derinliği bilgisi", check_metadata, ()), ("boşluk rengi", check_background, ()),
          ("küçüğü büyüt", check_enlarge, ()), ("hatalı dosyalar", check_errors, ())]
CASES += [(f"gerçek: {Path(p).name}", check_real, (p,)) for p in sys.argv[2:]]


def attempt(case):
    try:
        case[1](*case[2])
        return None
    except Exception as e:  # her durum raporlansın
        return f"{type(e).__name__}: {e}"


with ThreadPoolExecutor(4) as pool:
    results = list(pool.map(attempt, CASES))
for (title, *_), error in zip(CASES, results):
    print("GEÇTİ " if error is None else "KALDI ", title, "" if error is None else f"-> {error}")
sys.exit(any(results))
