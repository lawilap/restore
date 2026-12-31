"""restore: upscale scans, comics and photos in bulk.

  restore run INPUT... -o OUT                    (re-run to resume)
  restore run INPUT... -o OUT [-m MODEL] [--format webp|png|jpg] [--device cuda|cpu]
  restore models
"""
import argparse, time

from . import models, pages


def run(inputs, out, model="anime6b", fmt="webp", device=None, log=print):
    for src in pages.find_inputs(inputs):
        dst = pages.output_path(src, out, fmt)
        if dst.exists():
            log(f"skip (exists) {dst.name}")
            continue
        t, n = time.time(), 0
        w = pages.Writer(dst, fmt)
        for name, img in pages.read_pages(src):
            w.add(name, models.upscale(img, model, device))
            n += 1
        w.close()
        log(f"{dst.name}: {n} pages, {time.time() - t:.0f}s")


def main(argv=None):
    ap = argparse.ArgumentParser(prog="restore", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run"); r.add_argument("inputs", nargs="+"); r.add_argument("-o", "--out", required=True)
    r.add_argument("-m", "--model", default="anime6b", choices=list(models.REGISTRY))
    r.add_argument("--format", default="webp", choices=["webp", "png", "jpg"])
    r.add_argument("--device", choices=["cuda", "cpu"])
    sub.add_parser("models")
    a = ap.parse_args(argv)
    if a.cmd == "run":
        run(a.inputs, a.out, a.model, a.format, a.device)
    elif a.cmd == "models":
        for n, (_, lic, use) in models.REGISTRY.items():
            print(f"{n:10s} {lic:14s} {use}")


if __name__ == "__main__":
    main()
