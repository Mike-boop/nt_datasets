"""
Downsize PNG figures for the repository (investigation reports): longest side <= MAX_PX, palette-quantised.
usage: python -I shrink_png.py <in.png> <out.png> [max_px]
"""
import sys

from PIL import Image

MAX_PX = 1600


def shrink(src, dst, max_px=MAX_PX):
    """Write a downsized, 256-colour copy of src to dst."""
    im = Image.open(src).convert("RGB")
    im.thumbnail((max_px, max_px), Image.LANCZOS)
    im.quantize(colors=256, method=Image.Quantize.MEDIANCUT).save(dst, optimize=True)


if __name__ == "__main__":
    shrink(sys.argv[1], sys.argv[2], *(int(a) for a in sys.argv[3:4]))
