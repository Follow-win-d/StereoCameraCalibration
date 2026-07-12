@echo off
setlocal

call "C:\Program Files\Microsoft Visual Studio\2022\Community\Common7\Tools\VsDevCmd.bat" -arch=amd64
if errorlevel 1 exit /b %ERRORLEVEL%

set QT=D:\Qt\Qt5.13.0\5.13.0\msvc2017_64
set OPENCV=third_party\opencv

if not exist bin mkdir bin

cl /nologo /MD /std:c++17 /EHsc /utf-8 ^
  /DUNICODE /D_UNICODE /DWIN32 /D_WINDOWS /DNOMINMAX /DQT_WIDGETS_LIB /DQT_GUI_LIB /DQT_CORE_LIB ^
  /I src ^
  /I %OPENCV%\include ^
  /I %QT%\include ^
  /I %QT%\include\QtWidgets ^
  /I %QT%\include\QtGui ^
  /I %QT%\include\QtCore ^
  /c src\CalibrationCore.cpp src\CalibrationService.cpp src\ImageSetScanner.cpp src\CvQtBridge.cpp src\MainWindow.cpp src\main.cpp ^
  /Fo:bin\
if errorlevel 1 exit /b %ERRORLEVEL%

link /NOLOGO /SUBSYSTEM:WINDOWS /OUT:bin\CalibrationQtApp.exe ^
  bin\CalibrationCore.obj bin\CalibrationService.obj bin\ImageSetScanner.obj bin\CvQtBridge.obj bin\MainWindow.obj bin\main.obj ^
  /LIBPATH:%OPENCV%\x64\vc16\lib ^
  /LIBPATH:%QT%\lib ^
  opencv_world4100.lib Qt5Widgets.lib Qt5Gui.lib Qt5Core.lib qtmain.lib Shell32.lib
exit /b %ERRORLEVEL%
