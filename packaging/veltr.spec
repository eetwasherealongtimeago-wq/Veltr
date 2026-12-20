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

from PyInstaller.utils.hooks import collect_data_files, collect_submodules

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))  # noqa: F821 - SPECPATH is defined by PyInstaller
sys.path.insert(0, ROOT)
from veltr import __version__ as VERSION  # noqa: E402

ICONS = os.path.join(SPECPATH, "icons")  # noqa: F821
ICON = {"win32": os.path.join(ICONS, "icon.ico"), "darwin": os.path.join(ICONS, "icon.icns")}.get(sys.platform)

hidden = collect_submodules("veltr") + collect_submodules("uvicorn") + collect_submodules("websockets")
hidden += ["multipart", "python_multipart", "webview"]
datas = collect_data_files("veltr", excludes=["**/__pycache__/**", "**/*.pyc"])

a = Analysis(  # noqa: F821
    [os.path.join(SPECPATH, "entry.py")],  # noqa: F821
    pathex=[ROOT],
    datas=datas,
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
