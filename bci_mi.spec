# PyInstaller spec — build with:  pyinstaller bci_mi.spec --noconfirm
# Produces dist/MI_DECODER/MI_DECODER(.exe) (one-folder build: faster start, fewer antivirus false positives)
from PyInstaller.utils.hooks import collect_submodules

hidden = collect_submodules("sklearn.utils") + [
    "sklearn.discriminant_analysis", "sklearn.preprocessing", "sklearn.pipeline",
    "scipy.signal", "scipy.linalg", "scipy.stats", "scipy.ndimage",
    "serial.tools.list_ports",
    "ctypes", "winsound", "wave",
]

a = Analysis(
    ["run_gui.py"],
    pathex=["."],
    datas=[("sample_data/*.json", "sample_data")],
    hiddenimports=hidden,
    excludes=["matplotlib", "tkinter", "pandas", "lxml", "PIL", "PyQt5", "PyQt6", "IPython", "pytest",
              # unused Qt modules (keeps the build small)
              "PySide6.QtWebEngineCore", "PySide6.QtWebEngineWidgets", "PySide6.QtWebEngineQuick", "PySide6.QtWebChannel",
              "PySide6.Qt3DCore", "PySide6.Qt3DRender", "PySide6.Qt3DExtras", "PySide6.Qt3DInput", "PySide6.Qt3DLogic",
              "PySide6.Qt3DAnimation", "PySide6.QtQuick", "PySide6.QtQuick3D", "PySide6.QtQml", "PySide6.QtQuickWidgets",
              "PySide6.QtMultimedia", "PySide6.QtMultimediaWidgets", "PySide6.QtPdf", "PySide6.QtPdfWidgets",
              "PySide6.QtCharts", "PySide6.QtDataVisualization", "PySide6.QtGraphs", "PySide6.QtLocation",
              "PySide6.QtPositioning", "PySide6.QtSensors", "PySide6.QtBluetooth", "PySide6.QtNfc", "PySide6.QtSql",
              "PySide6.QtDesigner", "PySide6.QtHelp", "PySide6.QtSpatialAudio", "PySide6.QtTextToSpeech",
              "PySide6.QtRemoteObjects", "PySide6.QtScxml", "PySide6.QtHttpServer", "PySide6.QtWebSockets"],
)
pyz = PYZ(a.pure)
exe = EXE(pyz, a.scripts, [], exclude_binaries=True, name="MI_DECODER", console=False, icon="assets/mi_decoder.ico")
coll = COLLECT(exe, a.binaries, a.datas, name="MI_DECODER")
