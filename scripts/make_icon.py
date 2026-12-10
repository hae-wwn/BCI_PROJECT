"""Write assets/mi_decoder.ico (exe icon) from the logo drawn in bci/gui/icon.py.

    python scripts/make_icon.py        (needs Pillow; run once after changing the logo)
"""
import io
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from PIL import Image  # noqa: E402
from PySide6.QtCore import QBuffer  # noqa: E402
from PySide6.QtWidgets import QApplication  # noqa: E402

from bci.gui.icon import SIZES, render_logo  # noqa: E402


def main():
    app = QApplication.instance() or QApplication(sys.argv)  # noqa: F841
    imgs = []
    for s in sorted(SIZES, reverse=True):
        buf = QBuffer()
        buf.open(QBuffer.ReadWrite)
        render_logo(s).save(buf, "PNG")
        imgs.append(Image.open(io.BytesIO(bytes(buf.data()))).convert("RGBA"))
    out = ROOT / "assets" / "mi_decoder.ico"
    out.parent.mkdir(exist_ok=True)
    imgs[0].save(out, format="ICO", sizes=[(s, s) for s in SIZES], append_images=imgs[1:])
    print(out, out.stat().st_size, "bytes")


if __name__ == "__main__":
    main()
