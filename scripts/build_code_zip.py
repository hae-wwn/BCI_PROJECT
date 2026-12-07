"""Build the code-update asset: dist/bci-code-r<RUNTIME>.zip (+ .sha256).

The zip holds only the pure-Python `bci` package; the exe's launcher puts it in
front of sys.path on the next start.

    python scripts/build_code_zip.py [--check-tag v0.2.0]
"""
from __future__ import annotations

import argparse
import hashlib
import re
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def read_runtime() -> int:
    m = re.search(r"^RUNTIME\s*=\s*(\d+)", (ROOT / "run_gui.py").read_text(encoding="utf-8"), re.M)
    return int(m.group(1))


def read_version() -> str:
    m = re.search(r'__version__\s*=\s*"([^"]+)"', (ROOT / "bci" / "__init__.py").read_text(encoding="utf-8"))
    return m.group(1)


def build(out_dir: Path, set_version: str | None = None) -> Path:
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"bci-code-r{read_runtime()}.zip"
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for f in sorted((ROOT / "bci").rglob("*.py")):
            arc = f.relative_to(ROOT).as_posix()
            if set_version and arc == "bci/__init__.py":
                txt = re.sub(r'__version__\s*=\s*"[^"]+"', f'__version__ = "{set_version}"', f.read_text(encoding="utf-8"))
                z.writestr(arc, txt)
            else:
                z.write(f, arc)
    digest = hashlib.sha256(out.read_bytes()).hexdigest()
    (out_dir / (out.name + ".sha256")).write_text(f"{digest}  {out.name}\n")
    return out


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--out", default=str(ROOT / "dist"))
    p.add_argument("--check-tag", help="fail if this tag does not match bci.__version__")
    p.add_argument("--stage-test", metavar="VERSION",
                   help="CI: stage a fake code update with this version in the user's updates folder")
    p.add_argument("--print-version", action="store_true", help="print bci.__version__ and exit")
    a = p.parse_args(argv)
    if a.print_version:
        print(read_version())
        return
    if a.check_tag and a.check_tag.lstrip("v") != read_version():
        sys.exit(f"tag {a.check_tag} != bci.__version__ {read_version()} — bump bci/__init__.py first")
    if a.stage_test:
        sys.path.insert(0, str(ROOT))
        from bci import updater
        folder = updater.updates_dir()
        z = build(folder, set_version=a.stage_test)
        target = z.with_name(f"bci-code-{a.stage_test}.zip")
        z.replace(target)
        updater.write_current(folder, a.stage_test, target.name, read_runtime())
        print(f"staged {target}")
        return
    out = build(Path(a.out))
    print(f"{out} ({out.stat().st_size // 1024} KB), version {read_version()}, runtime r{read_runtime()}")


if __name__ == "__main__":
    main()
