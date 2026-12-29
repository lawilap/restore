"""Read pages from images, folders, CBZ/ZIP, CBR/RAR and PDF; write results."""
import io, re, zipfile
from pathlib import Path

import numpy as np
from PIL import Image

IMG_EXT = {".jpg", ".jpeg", ".png", ".webp", ".bmp", ".tif", ".tiff", ".gif"}
ARCHIVE_EXT = {".cbz", ".zip", ".cbr", ".rar", ".pdf"}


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
    if ext == ".pdf":
        return "pdf"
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
    elif k == "pdf":
        import pymupdf
        doc = pymupdf.open(p)
        for i, pg in enumerate(doc):
            imgs = pg.get_images(full=True)
            # Scanned PDFs: take the embedded page image as-is (no resampling loss).
            # Anything else (text/vector pages): render at 200 dpi.
            big = max(imgs, key=lambda m: m[2] * m[3]) if imgs else None
            if big and big[2] * big[3] >= 0.5 * (pg.rect.width * pg.rect.height):
                yield f"{i + 1:04d}.png", _rgb(doc.extract_image(big[0])["image"])
            else:
                yield f"{i + 1:04d}.png", np.asarray(Image.frombytes(
                    "RGB", *(lambda pm: ((pm.width, pm.height), pm.samples))(pg.get_pixmap(dpi=200))))
    else:
        raise ValueError(f"unsupported input: {p}")


def find_inputs(paths):
    """Expand CLI arguments: a folder of archives/PDFs means each one is a separate input;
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
    """image -> image; folder -> folder; archive/pdf -> .cbz"""
    src, out_dir = Path(src), Path(out_dir)
    k = kind(src)
    if k == "image":
        return out_dir / (src.stem + "." + fmt)
    if k == "dir":
        return out_dir / src.name
    return out_dir / (src.stem + ".cbz")


class Writer:
    """Writes to a temp name and renames on close, so an interrupted run never leaves a
    half-written file that a resume would mistake for finished."""

    def __init__(self, dst, fmt="webp", quality=92):
        self.dst, self.fmt, self.q = Path(dst), fmt, quality
        self.dst.parent.mkdir(parents=True, exist_ok=True)
        self.tmp = self.dst.with_name(self.dst.name + ".part")
        self.zip = zipfile.ZipFile(self.tmp, "w", zipfile.ZIP_STORED) if self.dst.suffix == ".cbz" else None
        self.single = self.dst.suffix.lower() in IMG_EXT and not self.zip
        self.n = 0
        if not self.zip and not self.single:
            self.tmp.mkdir(parents=True, exist_ok=True)

    def add(self, name, arr):
        data = encode(arr, self.fmt, self.q)
        self.n += 1
        if self.zip:
            self.zip.writestr(f"{self.n:04d}.{self.fmt}", data)
        elif self.single:
            self.tmp.write_bytes(data)
        else:
            f = self.tmp / (str(Path(name).with_suffix("." + self.fmt)))
            f.parent.mkdir(parents=True, exist_ok=True)
            f.write_bytes(data)

    def close(self):
        if self.zip:
            self.zip.close()
        self.tmp.replace(self.dst)
