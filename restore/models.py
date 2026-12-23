"""Model registry, download, and tiled GPU/CPU upscaling via spandrel."""
import os, urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("RESTORE_CACHE", Path.home() / ".cache" / "restore"))

GH = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
REGISTRY = {
    # name: (url, license, what it's good at)
    "anime6b": (GH + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth", "BSD-3-Clause",
                "comics, manga, line art, printed illustrations"),
    "x4plus": (GH + "v0.1.0/RealESRGAN_x4plus.pth", "BSD-3-Clause",
               "photos, mixed real-world images"),
    "general": (GH + "v0.2.5.0/realesr-general-x4v3.pth", "BSD-3-Clause",
                "scanned documents and books; small and fast"),
}


def weights(name):
    url = REGISTRY[name][0]
    dst = CACHE / url.rsplit("/", 1)[1]
    if not dst.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


_LOADED = {}


def load(name, device=None):
    import torch
    from spandrel import ModelLoader
    device = device or ("cuda" if torch.cuda.is_available() else "cpu")
    key = (name, device)
    if key not in _LOADED:
        m = ModelLoader().load_from_file(str(weights(name))).eval().to(device)
        half = device == "cuda" and m.supports_half
        if half:
            m.model.half()
        _LOADED[key] = (m, device, half)
    return _LOADED[key]


def upscale(img, name="anime6b", device=None, tile=384, overlap=32):
    """RGB uint8 HxWx3 -> RGB uint8 (H*s)x(W*s)x3.

    A full comic page at 4x needs more VRAM than most cards have, so it runs in tiles.
    Tiles overlap and are blended with feathered weights, so there are no seams."""
    import torch
    m, device, half = load(name, device)
    s = m.scale
    h, w = img.shape[:2]
    out = np.zeros((h * s, w * s, 3), np.float32)
    acc = np.zeros((h * s, w * s, 1), np.float32)
    step = tile - overlap
    ov = overlap * s

    def ramp(n, fade_in, fade_out):
        r = np.ones(n, np.float32)
        k = min(ov, n)
        if fade_in:
            r[:k] = np.linspace(1e-3, 1, k)
        if fade_out:
            r[-k:] = np.minimum(r[-k:], np.linspace(1, 1e-3, k))
        return r

    with torch.inference_mode():
        for y0 in range(0, max(h - overlap, 1), step):
            for x0 in range(0, max(w - overlap, 1), step):
                y1, x1 = min(y0 + tile, h), min(x0 + tile, w)
                t = torch.from_numpy(img[y0:y1, x0:x1]).permute(2, 0, 1)[None].to(device)
                t = (t.half() if half else t.float()) / 255.0
                o = m(t)[0].float().clamp(0, 1).permute(1, 2, 0).cpu().numpy()
                th, tw = o.shape[:2]
                # fade only where a neighbouring tile overlaps, never at the image border
                wgt = np.outer(ramp(th, y0 > 0, y1 < h), ramp(tw, x0 > 0, x1 < w))
                out[y0 * s:y1 * s, x0 * s:x1 * s] += o * wgt[..., None]
                acc[y0 * s:y1 * s, x0 * s:x1 * s] += wgt[..., None]
    return np.clip(out / np.maximum(acc, 1e-6) * 255 + 0.5, 0, 255).astype(np.uint8)
