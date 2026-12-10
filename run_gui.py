"""Entry point for running from source and for the PyInstaller exe.

    MI_DECODER(.exe)                  start the GUI
    MI_DECODER(.exe) --selftest       headless check of the core (used by CI on the built exe)
    MI_DECODER(.exe) --reset-updates  ignore downloaded code updates, use the bundled code

This file is frozen into the exe and is NOT replaced by code updates.
"""
import os
import sys

# Runtime generation of this exe. Bump it whenever requirements.txt changes:
# code updates are only offered to exes with the same RUNTIME.
RUNTIME = 1


def _purge_bci() -> None:
    for name in [m for m in sys.modules if m == "bci" or m.startswith("bci.")]:
        del sys.modules[name]


class _ZipFirstFinder:
    """Resolve `bci` / `bci.*` from the update zip before PyInstaller's bundled copy.

    PyInstaller's frozen importer sits in sys.meta_path ahead of the normal path
    finder, so adding the zip to sys.path alone would be ignored.
    """

    def __init__(self, zip_path: str):
        self.zip_path = zip_path

    def find_spec(self, name, path=None, target=None):
        if name != "bci" and not name.startswith("bci."):
            return None
        from importlib.machinery import PathFinder
        return PathFinder.find_spec(name, list(path) if path else [self.zip_path], target)


def activate_zip(zip_path: str) -> _ZipFirstFinder:
    _purge_bci()
    finder = _ZipFirstFinder(zip_path)
    sys.meta_path.insert(0, finder)
    return finder


def deactivate_zip(finder: _ZipFirstFinder) -> None:
    if finder in sys.meta_path:
        sys.meta_path.remove(finder)
    _purge_bci()


def load_code_update() -> str:
    """If a newer downloaded `bci` code zip is staged, load it instead of the bundled code.

    Returns a short description of the active code ("bundled" / "update 0.2.0" / "source").
    """
    if not getattr(sys, "frozen", False):
        return "source"
    os.environ["BCI_RUNTIME"] = str(RUNTIME)
    import bci                                   # bundled copy
    from bci import updater
    folder = updater.updates_dir()
    if "--reset-updates" in sys.argv:
        updater.reset_updates(folder)
    path = updater.select_update(folder, bci.__version__, RUNTIME)
    if path is None:
        return "bundled"
    finder = activate_zip(str(path))
    try:
        import bci as new_bci                    # verify the update imports cleanly
        import bci.gui.main_window               # noqa: F401
        if str(path) not in (new_bci.__file__ or ""):
            raise ImportError("update not picked up")
        return f"update {new_bci.__version__}"
    except Exception:                            # broken update -> fall back to bundled code
        deactivate_zip(finder)
        updater.mark_bad(folder)
        return "bundled (update failed)"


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
    if "--check-update-load" in sys.argv:          # CI: exit 0 only if a staged code update was loaded
        sys.exit(0 if load_code_update().startswith("update") else 1)
    os.environ["BCI_ACTIVE_CODE"] = load_code_update()
    from bci.gui import main
    main()
