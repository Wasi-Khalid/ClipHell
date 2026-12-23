"""Build Vancroft.app and a versioned macOS .dmg installer."""
from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DIST = ROOT / "dist"
BUILD = ROOT / "build"
STAGED_BIN = BUILD / "mac_bin"


def _read_version() -> str:
    env = (os.environ.get("VANCROFT_VERSION") or "").strip().lstrip("v")
    if env:
        return env
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else "2.0.0"


def _copy_ffmpeg_with_dylibs() -> None:
    if STAGED_BIN.exists():
        shutil.rmtree(STAGED_BIN)
    lib_dir = STAGED_BIN / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    ffmpeg = shutil.which("ffmpeg")
    ffprobe = shutil.which("ffprobe")
    if not ffmpeg or not ffprobe:
        raise SystemExit("ffmpeg and ffprobe must be installed on PATH.")

    copied_libs: set[Path] = set()

    def _otool_deps(binary: Path) -> list[str]:
        out = subprocess.check_output(["otool", "-L", str(binary)], text=True)
        deps: list[str] = []
        for line in out.splitlines()[1:]:
            dep = line.strip().split(" ", 1)[0]
            if dep.startswith("/opt/homebrew/") or dep.startswith("/usr/local/"):
                deps.append(dep)
        return deps

    def _relocate(binary: Path, is_dylib: bool = False) -> None:
        os.chmod(binary, 0o755)
        for dep in _otool_deps(binary):
            dep_path = Path(dep).resolve()
            if not dep_path.is_file():
                continue
            local_lib = lib_dir / dep_path.name
            if dep_path not in copied_libs:
                copied_libs.add(dep_path)
                shutil.copy2(dep_path, local_lib)
                subprocess.run(["install_name_tool", "-id", f"@loader_path/{dep_path.name}", str(local_lib)], check=False)
                _relocate(local_lib, is_dylib=True)
            prefix = "@loader_path" if is_dylib else "@executable_path/lib"
            subprocess.run(
                ["install_name_tool", "-change", dep, f"{prefix}/{dep_path.name}", str(binary)],
                check=False,
            )

    for src_bin in (Path(ffmpeg).resolve(), Path(ffprobe).resolve()):
        dst_bin = STAGED_BIN / src_bin.name
        shutil.copy2(src_bin, dst_bin)
        _relocate(dst_bin, is_dylib=False)


def main() -> None:
    version = _read_version()
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_icons.py")], check=True)
    _copy_ffmpeg_with_dylibs()

    icns = BUILD / "icons" / "vancroft.icns"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--windowed",
        "--name", "Vancroft",
        "--add-data", f"{ROOT / 'static'}:static",
        "--add-data", f"{ROOT / 'fonts'}:fonts",
        "--add-data", f"{ROOT / 'pyproject.toml'}:.",
        "--collect-data", "cv2",
        "--hidden-import", "vancroft.api",
        "--hidden-import", "vancroft.desktop",
        str(ROOT / "vancroft_app.py"),
    ]
    if icns.is_file():
        cmd.extend(["--icon", str(icns)])
    subprocess.run(cmd, cwd=ROOT, check=True)

    app_bundle = DIST / "Vancroft.app"
    res_bin = app_bundle / "Contents" / "Resources" / "bin"
    if res_bin.exists():
        shutil.rmtree(res_bin)
    shutil.copytree(STAGED_BIN, res_bin)

    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app_bundle)], check=False)

    dmg_path = DIST / f"Vancroft-v{version}-macOS-arm64.dmg"
    dmg_stage = BUILD / "dmg_stage"
    if dmg_stage.exists():
        shutil.rmtree(dmg_stage)
    dmg_stage.mkdir(parents=True)
    shutil.copytree(app_bundle, dmg_stage / "Vancroft.app", symlinks=True)
    os.symlink("/Applications", dmg_stage / "Applications")

    if dmg_path.exists():
        dmg_path.unlink()
    subprocess.run(
        [
            "hdiutil", "create",
            "-volname", "Vancroft",
            "-srcfolder", str(dmg_stage),
            "-ov", "-format", "UDZO",
            str(dmg_path),
        ],
        check=True,
    )
    print(f"Built {dmg_path}")


if __name__ == "__main__":
    main()
