"""GUI package. Imported lazily so that non-GUI parts (e.g. bci.gui.sound) load without Qt."""


def main():
    from .main_window import main as _main
    _main()


__all__ = ["main"]
