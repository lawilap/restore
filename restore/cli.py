"""restore: upscale a folder of scans.

  restore run INPUT... -o OUT
"""
import argparse
from pathlib import Path

import numpy as np
from PIL import Image

from . import models

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}


def find_images(inputs):
    out = []
    for a in map(Path, inputs):
        out += sorted(f for f in a.rglob("*") if f.suffix.lower() in IMG_EXT) if a.is_dir() else [a]
    return out


def run(inputs, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for src in find_images(inputs):
        img = np.asarray(Image.open(src))
        Image.fromarray(models.upscale(img)).save(out / (src.stem + ".png"))
        print("done", src.name)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="restore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("inputs", nargs="+"); r.add_argument("-o", "--out", required=True)
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.inputs, a.out)


if __name__ == "__main__":
    main()
