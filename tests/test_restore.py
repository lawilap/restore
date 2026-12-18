"""CPU-only tests; nothing here downloads a model unless marked slow."""
import numpy as np
import pytest
from PIL import Image

from restore import cli


def test_find_images_skips_other_files(tmp_path):
    for n in ["b.png", "a.jpg", "notes.txt"]:
        (tmp_path / n).write_bytes(b"x")
    assert [p.name for p in cli.find_images([tmp_path])] == ["a.jpg", "b.png"]


@pytest.mark.slow
def test_run_writes_4x_rgb(tmp_path):
    Image.fromarray(np.full((40, 30), 200, np.uint8)).save(tmp_path / "gray.png")  # grayscale input
    cli.run([tmp_path / "gray.png"], tmp_path / "out", "general")
    out = np.asarray(Image.open(tmp_path / "out" / "gray.png"))
    assert out.shape == (160, 120, 3)
