"""Read pages from images, folders, CBZ/ZIP and CBR/RAR; write results."""
import io, re, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
ARCHIVE_EXT = {".cbz", ".zip", ".cbr", ".rar"}


def natural_key(s):
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", str(s))]


def kind(path):
    p = Path(path)
    if p.is_dir():
        return "dir"
    ext = p.suffix.lower()
    if ext in {".cbz", ".zip"}:
        return "zip"
    if ext in {".cbr", ".rar"}:
        return "rar"
    if ext in IMG_EXT:
        return "image"
    return None


def _rgb(data):
    im = Image.open(io.BytesIO(data) if isinstance(data, bytes) else data)
    return np.asarray(im.convert("RGB"))


def read_pages(path):
    """Yield (page_name, RGB uint8 array) in reading order (natural sort: p9 before p10)."""
    p, k = Path(path), kind(path)
    if k == "image":
        yield p.name, _rgb(p)
    elif k == "dir":
        for f in sorted((f for f in p.rglob("*") if f.suffix.lower() in IMG_EXT),
                        key=lambda f: natural_key(f.relative_to(p))):
            yield f.relative_to(p).as_posix(), _rgb(f)
    elif k == "zip":
        with zipfile.ZipFile(p) as z:
            for n in sorted((n for n in z.namelist() if Path(n).suffix.lower() in IMG_EXT
                             and not n.startswith("__MACOSX")), key=natural_key):
                yield n, _rgb(z.read(n))
    elif k == "rar":
        try:
            import rarfile
        except ImportError:
            raise SystemExit("RAR archive: pip install rarfile, and install unrar or 7-Zip")
        with rarfile.RarFile(p) as z:
            for n in sorted((n for n in z.namelist() if Path(n).suffix.lower() in IMG_EXT), key=natural_key):
                yield n, _rgb(z.read(n))
    else:
        raise ValueError(f"unsupported input: {p}")


def find_inputs(paths):
    """A folder of archives means each archive is a separate input;
    a folder of plain images is one input (one book, one album)."""
    out = []
    for a in map(Path, paths):
        if a.is_dir():
            subs = sorted((f for f in a.iterdir() if f.is_file() and f.suffix.lower() in ARCHIVE_EXT), key=natural_key)
            out += subs if subs else [a]
        else:
            out.append(a)
    return out


def encode(arr, fmt="webp", quality=92):
    buf = io.BytesIO()
    im = Image.fromarray(arr)
    if fmt == "webp":
        im.save(buf, "WEBP", quality=quality, method=4)
    elif fmt == "jpg":
        im.save(buf, "JPEG", quality=quality, subsampling=0)
    else:
        im.save(buf, "PNG")
    return buf.getvalue()


def output_path(src, out_dir, fmt="webp"):
    """image -> image; folder -> folder; archive -> .cbz"""
    src, out_dir = Path(src), Path(out_dir)
    k = kind(src)
    if k == "image":
        return out_dir / (src.stem + "." + fmt)
    if k == "dir":
        return out_dir / src.name
    return out_dir / (src.stem + ".cbz")


class Writer:
    def __init__(self, dst, fmt="webp", quality=92):
        self.dst, self.fmt, self.q = Path(dst), fmt, quality
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        self.zip = zipfile.ZipFile(self.dst, "w", zipfile.ZIP_STORED) if self.dst.suffix == ".cbz" else None
        self.single = self.dst.suffix.lower() in IMG_EXT and not self.zip
        self.n = 0
        if not self.zip and not self.single:
            self.dst.mkdir(parents=True, exist_ok=True)

    def add(self, name, arr):
        data = encode(arr, self.fmt, self.q)
        self.n += 1
        if self.zip:
            self.zip.writestr(f"{self.n:04d}.{self.fmt}", data)
        elif self.single:
            self.dst.write_bytes(data)
        else:
            f = self.dst / (str(Path(name).with_suffix("." + self.fmt)))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)

    def close(self):
        if self.zip:
            self.zip.close()
