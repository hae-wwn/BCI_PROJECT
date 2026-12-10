"""In-app update via GitHub Releases.

Two kinds of update:
- code update  : small zip of the `bci` package (bci-code-r<RUNTIME>.zip), applied on restart.
- full update  : new runtime (Python/libraries changed) -> user downloads the new exe zip.

The frozen launcher (run_gui.py) owns RUNTIME and the loader; this module only
checks, downloads and stages updates.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import urllib.request
import zipfile
from dataclasses import dataclass
from pathlib import Path

REPO = "hae-wwn/BCI_PROJECT"
API_LATEST = f"https://api.github.com/repos/{REPO}/releases/latest"
UA = {"User-Agent": "BCI_MI-updater", "Accept": "application/vnd.github+json"}


def parse_version(v: str) -> tuple[int, ...]:
    m = re.findall(r"\d+", v or "")
    return tuple(int(x) for x in m[:3]) or (0,)


def updates_dir() -> Path:
    base = os.environ.get("LOCALAPPDATA") or os.path.join(Path.home(), ".local", "share")
    return Path(base) / "BCI_MI" / "updates"


def runtime_id() -> int:
    """Runtime generation of the running exe (0 = running from source)."""
    return int(os.environ.get("BCI_RUNTIME", "0"))


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


@dataclass
class UpdateInfo:
    version: str
    notes: str
    page_url: str
    kind: str                     # "code" | "full" | "none"
    code_url: str | None = None
    sha_url: str | None = None


def code_asset_name(runtime: int) -> str:
    return f"bci-code-r{runtime}.zip"


def evaluate_release(rel: dict, current: str, runtime: int) -> UpdateInfo:
    """Decide what update (if any) a release offers to this installation."""
    tag = rel.get("tag_name", "")
    info = UpdateInfo(tag.lstrip("v"), rel.get("body") or "", rel.get("html_url", ""), "none")
    if parse_version(tag) <= parse_version(current):
        return info
    assets = {a["name"]: a["browser_download_url"] for a in rel.get("assets", [])}
    name = code_asset_name(runtime)
    if runtime > 0 and name in assets:
        info.kind, info.code_url, info.sha_url = "code", assets[name], assets.get(name + ".sha256")
    else:
        info.kind = "full"
    return info


def fetch_latest(timeout: float = 6.0) -> dict:
    req = urllib.request.Request(API_LATEST, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode("utf-8"))


def check(current: str, timeout: float = 6.0) -> UpdateInfo:
    return evaluate_release(fetch_latest(timeout), current, runtime_id())


def _download(url: str, timeout: float = 30.0) -> bytes:
    req = urllib.request.Request(url, headers={"User-Agent": UA["User-Agent"]})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.read()


def validate_code_zip(path: Path) -> None:
    with zipfile.ZipFile(path) as z:
        names = set(z.namelist())
        if "bci/__init__.py" not in names or z.testzip() is not None:
            raise ValueError("Invalid update file")


def install_code_update(info: UpdateInfo, folder: Path | None = None) -> Path:
    """Download, verify and stage a code update. Takes effect on next start."""
    if info.kind != "code" or not info.code_url:
        raise ValueError("Not a code update")
    folder = folder or updates_dir()
    folder.mkdir(parents=True, exist_ok=True)
    data = _download(info.code_url)
    if info.sha_url:
        expected = _download(info.sha_url).decode().split()[0].strip().lower()
        if hashlib.sha256(data).hexdigest() != expected:
            raise ValueError("Downloaded file hash does not match")
    dst = folder / f"bci-code-{info.version}.zip"
    tmp = dst.with_suffix(".part")
    tmp.write_bytes(data)
    validate_code_zip(tmp)
    tmp.replace(dst)
    write_current(folder, info.version, dst.name, runtime_id())
    for old in folder.glob("bci-code-*.zip"):          # keep only the newest
        if old.name != dst.name:
            try:
                old.unlink()
            except OSError:
                pass
    return dst


def write_current(folder: Path, version: str, file: str, runtime: int) -> None:
    (folder / "current.json").write_text(json.dumps({"version": version, "file": file, "runtime": runtime}),
                                         encoding="utf-8")


def reset_updates(folder: Path | None = None) -> None:
    """Go back to the code bundled in the exe."""
    folder = folder or updates_dir()
    cur = folder / "current.json"
    if cur.exists():
        cur.unlink()


def select_update(folder: Path, bundled_version: str, runtime: int) -> Path | None:
    """Used by the launcher: path of a staged code zip that should be loaded, or None."""
    cur = folder / "current.json"
    if runtime <= 0 or not cur.exists():
        return None
    try:
        d = json.loads(cur.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    path = folder / d.get("file", "")
    if (d.get("runtime") != runtime or d.get("bad")
            or parse_version(d.get("version", "")) <= parse_version(bundled_version) or not path.is_file()):
        return None
    return path


def mark_bad(folder: Path) -> None:
    cur = folder / "current.json"
    try:
        d = json.loads(cur.read_text(encoding="utf-8"))
        d["bad"] = True
        cur.write_text(json.dumps(d), encoding="utf-8")
    except (OSError, ValueError):
        pass
