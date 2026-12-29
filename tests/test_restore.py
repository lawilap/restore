"""CPU-only tests with synthetic pages; nothing here downloads a model unless marked slow."""
import zipfile

import cv2
import numpy as np
import pytest
from PIL import Image

from restore import cli, pages


def _page(text="HELLO", w=300, h=400):
    img = np.full((h, w, 3), 235, np.uint8)
    cv2.putText(img, text, (20, 200), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (10, 10, 10), 3)
    cv2.rectangle(img, (10, 10), (w - 10, h - 10), (0, 0, 0), 3)
    return img


def _cbz(path, n=3, ext=".cbz"):
    p = path / f"book{ext}"
    with zipfile.ZipFile(p, "w") as z:
        for i in [10, 9, 1][:n]:
            z.writestr(f"p{i}.png", pages.encode(_page(f"P{i}"), "png"))
    return p


def test_natural_page_order(tmp_path):
    p = _cbz(tmp_path)
    assert [n for n, _ in pages.read_pages(p)] == ["p1.png", "p9.png", "p10.png"]


def test_folder_of_archives_is_one_input_each(tmp_path):
    for i in (2, 10, 1):
        (tmp_path / f"vol{i}.cbz").write_bytes(b"")
    assert [p.name for p in pages.find_inputs([tmp_path])] == ["vol1.cbz", "vol2.cbz", "vol10.cbz"]


def test_writer_is_atomic(tmp_path):
    src = _cbz(tmp_path)
    dst = pages.output_path(src, tmp_path / "out")
    w = pages.Writer(dst, "png")
    for n, img in pages.read_pages(src):
        assert not dst.exists()  # only the .part exists until close
        w.add(n, img)
    w.close()
    assert dst.exists() and not dst.with_name(dst.name + ".part").exists()


def test_pdf_pages_in_order(tmp_path):
    import pymupdf
    doc = pymupdf.open()
    for i in range(2):
        pg = doc.new_page(width=200, height=280)
        pg.insert_text((40, 140), f"page {i + 1}", fontsize=24)
    doc.save(tmp_path / "scan.pdf")
    got = list(pages.read_pages(tmp_path / "scan.pdf"))
    assert [n for n, _ in got] == ["0001.png", "0002.png"]
    assert got[0][1].ndim == 3


@pytest.mark.slow
def test_upscale_shape_and_no_seams():
    from restore import models
    img = _page(w=500, h=420)
    out = models.upscale(img, "general", "cpu", tile=128, overlap=16)
    assert out.shape == (1680, 2000, 3)
    # a flat background area spanning tile borders must stay flat (no seam lines)
    band = out[100:140, 80:1920].astype(int)
    assert band.std() < 6


@pytest.mark.slow
def test_run_writes_4x_cbz(tmp_path):
    src = _cbz(tmp_path, n=1)
    cli.run([src], tmp_path / "out", "general", "png")
    with zipfile.ZipFile(tmp_path / "out" / "book.cbz") as z:
        assert np.asarray(Image.open(z.open("0001.png"))).shape == (1600, 1200, 3)
