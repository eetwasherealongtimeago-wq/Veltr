# PyInstaller spec for Veltr. Build with `python packaging/build.py`, which runs this and then packages
# the result (NSIS setup on Windows, a zip of Veltr.app on macOS).
#
# Two programs share one folder: Veltr (the desktop app, no console window on Windows) and veltr-cli
# (the same program with a console, for `veltr-cli run ...`, `report`, `info` and `--self-test`).
# Veltr's own modules are collected as source files rather than into the archive, so numba can cache
# compiled kernels for them (its cache needs the source file); the app sets NUMBA_CACHE_DIR to the
# user's cache folder and never writes bytecode into the installed app.
import os
import sys

from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))  # noqa: F821 - SPECPATH is defined by PyInstaller
sys.path.insert(0, ROOT)
from veltr import __version__ as VERSION  # noqa: E402

ICONS = os.path.join(SPECPATH, "icons")  # noqa: F821
ICON = {"win32": os.path.join(ICONS, "icon.ico"), "darwin": os.path.join(ICONS, "icon.icns")}.get(sys.platform)

hidden = collect_submodules("veltr") + collect_submodules("uvicorn") + collect_submodules("websockets")
hidden += ["multipart", "python_multipart", "webview"]
datas = collect_data_files("veltr", excludes=["**/__pycache__/**", "**/*.pyc"])
# pyamg (multigrid for large structural models) reads its own version from its package metadata when imported, so
# without the metadata `import pyamg` fails in the app and large models fall back to the slow Jacobi-CG solver.
hidden += [m for m in collect_submodules("pyamg") if ".tests" not in m and "._tools" not in m and "._shared.testing" not in m]
hidden += ["pyamg._tools._tester"]
datas += copy_metadata("pyamg")
binaries = []
try:  # SDL2 for wheels, pedals and controllers: PySDL2 and the core SDL2 library from pysdl2-dll (not its image,
    # sound and font libraries, which Veltr does not use)
    import sdl2dll
    hidden += [m for m in collect_submodules("sdl2") if not m.startswith(("sdl2.ext", "sdl2.sdlimage", "sdl2.sdlmixer",
                                                                             "sdl2.sdlttf", "sdl2.sdlgfx", "sdl2.test"))]
    hidden += ["sdl2dll"]
    dll_dir = os.path.join(os.path.dirname(sdl2dll.__file__), "dll")
    for root, _dirs, files in os.walk(dll_dir):
        for f in files:
            src = os.path.join(root, f)
            rel = os.path.relpath(root, os.path.dirname(dll_dir))
            core = f in ("SDL2.dll", "libSDL2-2.0.so", "libSDL2-2.0.so.0", "libSDL2.dylib") or "SDL2.framework" in src
            if core:
                binaries.append((src, os.path.join("sdl2dll", rel)))
    if not binaries:
        print("SDL2 library not found in pysdl2-dll; wheels will not be available")
except Exception as e:  # the app still runs without it: keyboard and browser gamepad input
    print("SDL2 not bundled:", e)

a = Analysis(  # noqa: F821
    [os.path.join(SPECPATH, "entry.py")],  # noqa: F821
    pathex=[ROOT],
    datas=datas,
    binaries=binaries,
    hiddenimports=hidden,
    excludes=["tkinter", "_tkinter", "pytest", "playwright", "IPython", "matplotlib", "notebook", "jupyter", "PIL"],
    module_collection_mode={"veltr": "py"},
    noarchive=False,
)
pyz = PYZ(a.pure)  # noqa: F821

version_file = None
if sys.platform == "win32":
    from PyInstaller.utils.win32.versioninfo import (FixedFileInfo, StringFileInfo, StringStruct, StringTable,
                                                     VarFileInfo, VarStruct, VSVersionInfo)
    nums = tuple(int(x) for x in VERSION.split("-")[0].split("+")[0].split(".")[:3]) + (0,)
    version_file = VSVersionInfo(
        ffi=FixedFileInfo(filevers=nums, prodvers=nums),
        kids=[StringFileInfo([StringTable("040904B0", [
            StringStruct("CompanyName", "Veltr contributors"), StringStruct("FileDescription", "Veltr"),
            StringStruct("FileVersion", VERSION), StringStruct("ProductName", "Veltr"), StringStruct("ProductVersion", VERSION),
            StringStruct("LegalCopyright", "Copyright (c) 2026 Veltr contributors")])]),
            VarFileInfo([VarStruct("Translation", [1033, 1200])])])

common = dict(exclude_binaries=True, debug=False, strip=False, upx=False, icon=ICON, version=version_file,
              argv_emulation=False, codesign_identity=None, entitlements_file=None)
app_exe = EXE(pyz, a.scripts, [], name="Veltr", console=False, disable_windowed_traceback=False, **common)  # noqa: F821
cli_exe = EXE(pyz, a.scripts, [], name="veltr-cli", console=True, **common)  # noqa: F821
coll = COLLECT(app_exe, cli_exe, a.binaries, a.datas, strip=False, upx=False, name="Veltr")  # noqa: F821

if sys.platform == "darwin":
    BUNDLE(  # noqa: F821
        coll,
        name="Veltr.app",
        icon=ICON,
        bundle_identifier="app.veltr.workstation",
        version=VERSION,
        info_plist={
            "CFBundleName": "Veltr",
            "CFBundleDisplayName": "Veltr",
            "CFBundleShortVersionString": VERSION,
            "CFBundleVersion": VERSION,
            "LSMinimumSystemVersion": "12.3",  # SciPy's Apple Silicon build needs 12.3
            "LSApplicationCategoryType": "public.app-category.developer-tools",
            "NSHighResolutionCapable": True,
            "NSRequiresAquaSystemAppearance": False,
            "NSHumanReadableCopyright": "Copyright (c) 2026 Veltr contributors",
            # the window shows the local server on 127.0.0.1
            "NSAppTransportSecurity": {"NSAllowsLocalNetworking": True},
        },
    )
