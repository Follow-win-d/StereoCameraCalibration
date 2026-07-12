# CalibrationQtApp

Standalone Qt Widgets calibration tool.

The application is intentionally isolated from the original Crosslaser project. The calibration logic was copied into `src/CalibrationCore.*` and the project links OpenCV from `third_party/opencv` by relative path. Qt is expected at `D:/Qt/Qt5.13.0/5.13.0/msvc2017_64`.

## Build

Build with MSBuild:

```bat
build_release.bat
```

If MSBuild is unavailable or stalls, use the direct compiler fallback:

```bat
build_manual.bat
```

The executable is written to `bin/CalibrationQtApp.exe`.

## Runtime

Run:

```powershell
.\deploy_runtime.ps1
```

This copies the Qt runtime DLLs and `platforms/qwindows.dll` beside the executable. OpenCV runtime DLLs are already expected under `bin/`.
