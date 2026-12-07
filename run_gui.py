"""Entry point for running from source and for the PyInstaller exe.

    BCI_MI(.exe)              start the GUI
    BCI_MI(.exe) --selftest   headless check of the core (used by CI on the built exe)
"""
import sys


def selftest() -> int:
    from bci import PipelineConfig
    from bci.acquisition import UnicornParser, simulate_session
    from bci.model import train
    rec = simulate_session(10, fix=1.5, cue_dur=3.0, rest=(1.0, 1.5), seed=0)
    m = train(rec, PipelineConfig())
    assert UnicornParser().feed(bytes([0xC0, 0x00, 0x0F] + [0] * 40 + [0x0D, 0x0A])).shape == (1, 8)
    from PySide6.QtWidgets import QApplication
    from bci.gui.main_window import MainWindow
    app = QApplication.instance() or QApplication(sys.argv)
    w = MainWindow()
    w.close()
    print(f"selftest ok: CV {m.cv.acc:.2f} on {m.cv.n_used} simulated trials")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        sys.exit(selftest())
    from bci.gui import main
    main()
