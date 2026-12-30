"""Test fotoğraflarını üretir. Gereken: pip install pillow-heif numpy

Fotoğraflar kayıpsız (RGB 4:4:4) kodlanır. Böylece doğru cevap başka bir çözücünün
çıktısı değil, buradaki özgün piksellerdir; .rgb dosyalarında saklanır.
"""
import json
from pathlib import Path

import numpy as np
import pillow_heif
from PIL import Image, ImageCms

OUT = Path(__file__).parent / "fixtures"
OUT.mkdir(exist_ok=True)
rng = np.random.default_rng(7)


def scene(w, h, levels):
    """Geçiş + gürültü + keskin kenar + uç değerler."""
    y, x = np.mgrid[0:h, 0:w]
    img = np.stack([x / w, y / h, (x + y) / (w + h)], -1) * (levels - 1)
    img += rng.normal(0, levels / 40, img.shape)
    img[h // 4 : h // 2, w // 4 : w // 2] = (levels - 1, 0, levels // 3)
    return img.clip(0, levels - 1)


meta = {}


def save(name, pixels, bits=8, upright=None, **options):
    h, w = pixels.shape[:2]
    raw, mode = (pixels.astype("u1"), "RGB") if bits == 8 else (pixels.astype("<u2") << (16 - bits), "RGB;16")
    pillow_heif.encode(mode, (w, h), raw.tobytes(), OUT / f"{name}.heic", quality=-1, chroma=444,
                       matrix_coefficients=0, **options)
    shown = pixels if upright is None else upright
    shown.astype("u1" if bits == 8 else "<u2").tofile(OUT / f"{name}.rgb")
    meta[name] = {"width": shown.shape[1], "height": shown.shape[0], "bits": bits}


p3 = scene(161, 120, 256).astype("u1")
save("a", p3, icc_profile=ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB")).tobytes())
save("b", scene(90, 120, 256).astype("u1"))
save("small", scene(64, 48, 256).astype("u1"))
save("deep", scene(100, 120, 1024).astype("u2"), bits=10)

# Dikey tutulan telefon: algılayıcı verisi yatay, dosyada "90° sağa çevir" bilgisi var.
sensor = scene(130, 70, 256).astype("u1")
exif = Image.Exif()
exif[0x0112] = 6
save("rotated", sensor, upright=np.rot90(sensor, -1), exif=exif.tobytes())

(OUT / "expected.json").write_text(json.dumps(meta, indent=2) + "\n")
print(meta)
