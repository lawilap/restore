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


@pytest.mark.slow
def test_run_writes_4x_cbz(tmp_path):
    src = _cbz(tmp_path, n=1)
    cli.run([src], tmp_path / "out", "general", "png")
    with zipfile.ZipFile(tmp_path / "out" / "book.cbz") as z:
        assert np.asarray(Image.open(z.open("0001.png"))).shape == (1600, 1200, 3)
