"""Các phép biến đổi ảnh dùng chung cho YOLOv8 và VQA (tất định theo image_id)."""
import io, zlib
import numpy as np
from PIL import Image, ImageFilter, ImageOps
CONDS = ["none", "down512", "hflip", "crop80", "invert", "jpeg30", "noise10", "blur2", "rot90"]


def transform(im, cond, iid):
    im = im.convert("RGB"); w, h = im.size
    if cond.startswith("down"):
        s = int(cond[4:]) / max(w, h)
        return im.resize((max(1, round(w * s)), max(1, round(h * s))), Image.BILINEAR) if s < 1 else im
    if cond == "jpeg30":
        b = io.BytesIO(); im.save(b, "JPEG", quality=30); b.seek(0); return Image.open(b).convert("RGB")
    if cond == "blur2": return im.filter(ImageFilter.GaussianBlur(2))
    if cond == "noise10":
        a = np.asarray(im, dtype=np.float32); n = np.random.default_rng(zlib.crc32(iid.encode())).normal(0, 10, a.shape[:2])[..., None]
        return Image.fromarray(np.clip(a + n, 0, 255).astype(np.uint8))
    if cond == "hflip": return ImageOps.mirror(im)
    if cond == "rot90": return im.rotate(90, expand=True)
    if cond == "crop80":
        dx, dy = int(w * .1), int(h * .1); return im.crop((dx, dy, w - dx, h - dy))
    if cond == "invert": return ImageOps.invert(im)
    return im
