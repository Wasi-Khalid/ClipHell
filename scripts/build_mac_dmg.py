"""Build ClipHell.app and a versioned macOS .dmg installer."""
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

BREW_SEARCH_DIRS = (
    Path("/opt/homebrew/opt/ffmpeg-full/bin"),
    Path("/opt/homebrew/bin"),
    Path("/usr/local/opt/ffmpeg-full/bin"),
    Path("/usr/local/bin"),
)


def _read_version() -> str:
    env = (os.environ.get("CLIPHELL_VERSION") or "").strip().lstrip("v")
    if env:
        return env
    text = (ROOT / "pyproject.toml").read_text(encoding="utf-8")
    m = re.search(r'^version\s*=\s*"([^"]+)"', text, re.M)
    return m.group(1) if m else "2.1.0"


def _find_tool(name: str) -> Path | None:
    for d in BREW_SEARCH_DIRS:
        cand = d / name
        if cand.is_file():
            return cand
    found = shutil.which(name)
    return Path(found) if found else None


def _otool_lines(binary: Path) -> list[str]:
    out = subprocess.check_output(["otool", "-L", str(binary)], text=True)
    return [line.strip().split(" ", 1)[0] for line in out.splitlines()[1:] if line.strip()]


def _otool_rpaths(binary: Path) -> list[str]:
    out = subprocess.check_output(["otool", "-l", str(binary)], text=True)
    rpaths: list[str] = []
    lines = out.splitlines()
    for i, line in enumerate(lines):
        if line.strip() == "cmd LC_RPATH":
            for j in range(i + 1, min(i + 6, len(lines))):
                if lines[j].strip().startswith("path "):
                    rpaths.append(lines[j].strip().split(" ", 1)[1].split(" (offset", 1)[0])
                    break
    return rpaths


def _resolve_dep(dep: str, owner: Path, rpaths: list[str]) -> Path | None:
    if dep.startswith("/opt/homebrew/") or dep.startswith("/usr/local/"):
        p = Path(dep)
        return p.resolve() if p.is_file() else None
    if dep.startswith("@loader_path/"):
        p = owner.parent / dep.removeprefix("@loader_path/")
        return p.resolve() if p.is_file() else None
    if dep.startswith("@executable_path/"):
        p = owner.parent / dep.removeprefix("@executable_path/")
        return p.resolve() if p.is_file() else None
    if dep.startswith("@rpath/"):
        tail = dep.removeprefix("@rpath/")
        for rp in rpaths:
            expanded = rp.replace("@loader_path", str(owner.parent)).replace("@executable_path", str(owner.parent))
            p = Path(expanded) / tail
            if p.is_file():
                return p.resolve()
    return None


def _stage_mac_tools() -> None:
    if STAGED_BIN.exists():
        shutil.rmtree(STAGED_BIN)
    lib_dir = STAGED_BIN / "lib"
    lib_dir.mkdir(parents=True, exist_ok=True)

    tools = ["ffmpeg", "ffprobe"]
    if _find_tool("deno"):
        tools.append("deno")

    copied: dict[Path, str] = {}

    def _relocate(staged_path: Path, orig_path: Path, is_bin: bool) -> None:
        os.chmod(staged_path, 0o755)
        rpaths = _otool_rpaths(orig_path)
        for dep in _otool_lines(orig_path):
            resolved = _resolve_dep(dep, orig_path, rpaths)
            if resolved is None:
                continue
            if resolved == orig_path:
                continue
            if resolved not in copied:
                base = resolved.name
                if base in copied.values():
                    base = f"{resolved.parent.name}_{base}"
                copied[resolved] = base
                dst_lib = lib_dir / base
                shutil.copy2(resolved, dst_lib)
                os.chmod(dst_lib, 0o755)
                subprocess.run(
                    ["install_name_tool", "-id", f"@loader_path/{base}", str(dst_lib)],
                    check=True,
                )
                _relocate(dst_lib, resolved, is_bin=False)
            target_name = copied[resolved]
            new_ref = f"@loader_path/lib/{target_name}" if is_bin else f"@loader_path/{target_name}"
            subprocess.run(
                ["install_name_tool", "-change", dep, new_ref, str(staged_path)],
                check=False,
            )

    for name in tools:
        src = _find_tool(name)
        if not src:
            raise SystemExit(f"Required tool not found: {name}")
        if name == "ffmpeg":
            filters = subprocess.check_output([str(src), "-filters"], text=True, stderr=subprocess.DEVNULL)
            if " ass " not in filters and " subtitles " not in filters:
                raise SystemExit(f"{src} lacks libass support. Install ffmpeg-full first.")
        real_src = src.resolve()
        dst = STAGED_BIN / name
        shutil.copy2(real_src, dst)
        _relocate(dst, real_src, is_bin=True)

    for item in list(lib_dir.glob("*.dylib")) + [STAGED_BIN / t for t in tools]:
        subprocess.run(
            ["codesign", "--force", "--sign", "-", str(item)],
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
    print(f"Staged macOS tools ({', '.join(tools)}) + {len(copied)} dylibs")


def main() -> None:
    version = _read_version()
    machine = subprocess.check_output(["uname", "-m"], text=True).strip()
    mac_arch = "arm64" if machine == "arm64" else "x64"
    subprocess.run([sys.executable, str(ROOT / "scripts" / "make_icons.py")], check=True)
    _stage_mac_tools()

    icns = BUILD / "icons" / "cliphell.icns"
    cmd = [
        sys.executable, "-m", "PyInstaller",
        "--noconfirm", "--clean", "--windowed",
        "--name", "ClipHell",
        "--add-data", f"{ROOT / 'static'}:static",
        "--add-data", f"{ROOT / 'fonts'}:fonts",
        "--add-data", f"{ROOT / 'pyproject.toml'}:.",
        "--collect-data", "cv2",
        "--collect-all", "faster_whisper",
        "--collect-all", "ctranslate2",
        "--collect-all", "yt_dlp_ejs",
        "--collect-all", "webview",
        "--hidden-import", "cliphell.api",
        "--hidden-import", "cliphell.desktop",
        "--hidden-import", "uvicorn.logging",
        "--hidden-import", "uvicorn.loops.auto",
        "--hidden-import", "uvicorn.protocols.http.auto",
        "--hidden-import", "uvicorn.protocols.websockets.auto",
        "--hidden-import", "uvicorn.lifespan.on",
        str(ROOT / "cliphell_app.py"),
    ]
    if icns.is_file():
        cmd.extend(["--icon", str(icns)])
    subprocess.run(cmd, cwd=ROOT, check=True)

    # Copy staged CLI tools after PyInstaller so it never rewrites their @loader_path dylibs.
    app_bundle = DIST / "ClipHell.app"
    plist_path = app_bundle / "Contents" / "Info.plist"
    if plist_path.is_file():
        import plistlib

        with plist_path.open("rb") as fh:
            info = plistlib.load(fh)
        info["CFBundleShortVersionString"] = version
        info["CFBundleVersion"] = version
        info["CFBundleIdentifier"] = "co.vancroft.cliphell"
        with plist_path.open("wb") as fh:
            plistlib.dump(info, fh)
    res_bin = app_bundle / "Contents" / "Resources" / "bin"
    if res_bin.exists():
        shutil.rmtree(res_bin)
    shutil.copytree(STAGED_BIN, res_bin)

    subprocess.run(["codesign", "--force", "--deep", "--sign", "-", str(app_bundle)], check=True)

    dmg_path = DIST / f"ClipHell-v{version}-macOS-{mac_arch}.dmg"
    dmg_stage = BUILD / "dmg_stage"
    if dmg_stage.exists():
        shutil.rmtree(dmg_stage)
    dmg_stage.mkdir(parents=True)
    shutil.copytree(app_bundle, dmg_stage / "ClipHell.app", symlinks=True)
    os.symlink("/Applications", dmg_stage / "Applications")

    if dmg_path.exists():
        dmg_path.unlink()
    subprocess.run(
        [
            "hdiutil", "create",
            "-volname", "ClipHell",
            "-srcfolder", str(dmg_stage),
            "-ov", "-format", "UDZO",
            str(dmg_path),
        ],
        check=True,
    )
    print(f"Built {dmg_path}")


if __name__ == "__main__":
    main()
