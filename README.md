# restore

Upscale a whole folder of old scans or comic pages in one go, on your own GPU.

Chat assistants are great at cleaning up one image. I had a few thousand pages, so this runs
Real-ESRGAN (the anime 6B model, which suits printed line art) over every image in a folder.

```bash
pip install git+https://github.com/lawilap/restore
restore run ./scans -o ./restored
```

The model weights (~18 MB) download on first use to `~/.cache/restore`.

Works on CPU too, just slowly.
