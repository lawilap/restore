# restore

Upscale a whole folder of old scans or comic pages in one go, on your own GPU.

Chat assistants are great at cleaning up one image. I had a few thousand pages, so this runs
Real-ESRGAN (the anime 6B model, which suits printed line art) over every image in a folder.

![Before and after on a 1940s public-domain comic page](docs/before_after.webp)
<sub>Left: the original scan, enlarged. Right: `restore run` with the default model.</sub>

```bash
pip install git+https://github.com/lawilap/restore
restore run ./scans -o ./restored    # safe to stop; re-run to resume
```

Reads single images, folders of images, and **CBZ / CBR / ZIP / RAR** archives and **PDFs**. Archives and PDFs
come out as CBZ with pages in reading order (`page9` before `page10`, which plain sorting gets wrong).
Output is WebP by default; `--format png` or `jpg` if you prefer.

Each output is written under a temporary name and renamed when complete, so stopping halfway
never leaves a file that looks finished. Re-running skips outputs that already exist.

## Models

| Name | Good for | License |
|------|----------|---------|
| anime6b (default) | comics, manga, line art, printed illustration | BSD-3 |
| x4plus | photos | BSD-3 |
| general | scanned documents and books, fast | BSD-3 |

```bash
restore run ./family-photos -o ./out -m x4plus
```

Weights download on first use to `~/.cache/restore`.

Large pages are processed in overlapping tiles blended with feathered edges, so a 4,000-pixel page
fits in 8 GB of VRAM with no visible seams. On CUDA it runs in half precision. Works on CPU too,
just slowly (`--device cpu`).

## Sample images

`samples/` holds public-domain comic pages from Wikimedia Commons, listed in
[samples/SOURCES.md](samples/SOURCES.md). Try `restore run samples -o out`.
