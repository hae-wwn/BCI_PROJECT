import json
import subprocess
import sys
import zipfile
from pathlib import Path

from bci import updater

ROOT = Path(__file__).resolve().parents[1]


def rel(tag, assets=()):
    return {"tag_name": tag, "body": "notes", "html_url": "https://x/rel",
            "assets": [{"name": n, "browser_download_url": f"https://x/{n}"} for n in assets]}


def test_parse_version():
    assert updater.parse_version("v0.10.2") == (0, 10, 2)
    assert updater.parse_version("0.2.0") > updater.parse_version("0.1.9")


def test_evaluate_release():
    code = ["bci-code-r1.zip", "bci-code-r1.zip.sha256", "MI_DECODER-windows.zip"]
    assert updater.evaluate_release(rel("v0.1.0", code), "0.1.0", 1).kind == "none"
    u = updater.evaluate_release(rel("v0.2.0", code), "0.1.0", 1)
    assert u.kind == "code" and u.code_url.endswith("bci-code-r1.zip") and u.sha_url.endswith(".sha256")
    assert updater.evaluate_release(rel("v0.2.0", ["bci-code-r2.zip"]), "0.1.0", 1).kind == "full"   # new runtime
    assert updater.evaluate_release(rel("v0.2.0", code), "0.1.0", 0).kind == "full"                  # source run


def test_select_update(tmp_path):
    z = tmp_path / "bci-code-0.2.0.zip"
    z.write_bytes(b"x")
    updater.write_current(tmp_path, "0.2.0", z.name, 1)
    assert updater.select_update(tmp_path, "0.1.0", 1) == z
    assert updater.select_update(tmp_path, "0.2.0", 1) is None          # bundled already as new
    assert updater.select_update(tmp_path, "0.1.0", 2) is None          # different runtime
    updater.mark_bad(tmp_path)
    assert updater.select_update(tmp_path, "0.1.0", 1) is None          # marked broken
    updater.reset_updates(tmp_path)
    assert not (tmp_path / "current.json").exists()


def test_code_zip_build_and_validate(tmp_path):
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_code_zip
    out = build_code_zip.build(tmp_path, set_version="9.9.9")
    updater.validate_code_zip(out)
    with zipfile.ZipFile(out) as zf:
        assert '__version__ = "9.9.9"' in zf.read("bci/__init__.py").decode()
        assert "bci/gui/main_window.py" in zf.namelist()
    assert (tmp_path / (out.name + ".sha256")).read_text().split()[0]


def test_zip_takes_priority_over_installed_copy(tmp_path):
    """The launcher's finder must load bci from the zip even when another copy is importable."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import build_code_zip
    out = build_code_zip.build(tmp_path, set_version="9.9.9")
    code = (f"import sys; sys.path.insert(0, {str(ROOT)!r}); import run_gui, bci; assert bci.__version__ != '9.9.9';"
            f"f = run_gui.activate_zip({str(out)!r}); import bci, bci.model;"
            "print(bci.__version__, bci.model.__file__);"
            "run_gui.deactivate_zip(f); import bci; print(bci.__version__)")
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    first, second = r.stdout.strip().splitlines()
    assert first.startswith("9.9.9") and out.name in first
    assert second != "9.9.9"


def test_current_json_format(tmp_path):
    updater.write_current(tmp_path, "0.3.0", "bci-code-0.3.0.zip", 1)
    assert json.loads((tmp_path / "current.json").read_text()) == {"version": "0.3.0", "file": "bci-code-0.3.0.zip", "runtime": 1}
