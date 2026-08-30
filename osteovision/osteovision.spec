# PyInstaller spec for OsteoVision (design doc section 2, milestone 10).
# Build with: pyinstaller osteovision.spec
from PyInstaller.utils.hooks import collect_all

datas = [("data/bones.json", "data"), ("models/pose_landmarker_full.task", "models")]
binaries = []
hiddenimports = []

for pkg in ("mediapipe", "cairo"):
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

a = Analysis(
    ["main.py"],
    pathex=[],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[],
    noarchive=False,
)
pyz = PYZ(a.pure)

# One-directory build rather than one-file: a one-file .exe would have to
# self-extract ~150MB to %TEMP% (on C:) on *every* launch, which is a bad
# fit for a machine where C: runs close to full. This layout extracts once
# at build time and runs directly from dist/OsteoVision/ instead.
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="OsteoVision",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)
coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    strip=False,
    upx=False,
    name="OsteoVision",
)
