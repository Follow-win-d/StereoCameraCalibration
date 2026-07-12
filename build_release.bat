@echo off
setlocal

set MSBUILD=C:\Program Files\Microsoft Visual Studio\2022\Community\MSBuild\Current\Bin\amd64\MSBuild.exe

if not exist "%MSBUILD%" (
  echo MSBuild not found: %MSBUILD%
  exit /b 1
)

"%MSBUILD%" CalibrationQtApp.vcxproj -p:Configuration=Release -p:Platform=x64 -v:minimal
exit /b %ERRORLEVEL%
