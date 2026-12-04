"""Download Real-ESRGAN weights and upscale with spandrel."""
import os, urllib.request
from pathlib import Path

import numpy as np

CACHE = Path(os.environ.get("RESTORE_CACHE", Path.home() / ".cache" / "restore"))

GH = "https://github.com/xinntao/Real-ESRGAN/releases/download/"
REGISTRY = {
    "anime6b": GH + "v0.2.2.4/RealESRGAN_x4plus_anime_6B.pth",
}


def weights(name):
    url = REGISTRY[name]
    dst = CACHE / url.rsplit("/", 1)[1]
    if not dst.exists():
        CACHE.mkdir(parents=True, exist_ok=True)
        print(f"downloading {name} ...", flush=True)
        urllib.request.urlretrieve(url, dst)
    return dst


_LOADED = {}


def load(name):
    import torch
    from spandrel import ModelLoader
    if name not in _LOADED:
        device = "cuda" if torch.cuda.is_available() else "cpu"
        _LOADED[name] = (ModelLoader().load_from_file(str(weights(name))).eval().to(device), device)
    return _LOADED[name]


def upscale(img, name="anime6b"):
    """RGB uint8 HxWx3 -> RGB uint8, 4x."""
    import torch
    m, device = load(name)
    t = torch.from_numpy(img).permute(2, 0, 1)[None].float().to(device) / 255.0
    with torch.inference_mode():
        o = m(t)[0].clamp(0, 1).permute(1, 2, 0).cpu().numpy()
    return (o * 255 + 0.5).astype(np.uint8)
