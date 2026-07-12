QT += widgets

TEMPLATE = app
TARGET = CalibrationQtApp
CONFIG += c++17

DESTDIR = $$PWD/bin
OBJECTS_DIR = $$PWD/build/obj
MOC_DIR = $$PWD/build/moc
RCC_DIR = $$PWD/build/rcc
UI_DIR = $$PWD/build/ui

win32:QMAKE_CXXFLAGS += /utf-8 /EHsc
win32:DEFINES += NOMINMAX

OPENCV_DIR = $$PWD/third_party/opencv
INCLUDEPATH += $$OPENCV_DIR/include

win32:CONFIG(release, debug|release): LIBS += -L$$OPENCV_DIR/x64/vc16/lib -lopencv_world4100
win32:CONFIG(debug, debug|release): LIBS += -L$$OPENCV_DIR/x64/vc16/lib -lopencv_world4100d

SOURCES += \
    src/main.cpp \
    src/MainWindow.cpp \
    src/CalibrationCore.cpp \
    src/CalibrationService.cpp \
    src/CvQtBridge.cpp \
    src/ImageSetScanner.cpp

HEADERS += \
    src/MainWindow.h \
    src/CalibrationCore.h \
    src/CalibrationService.h \
    src/CvQtBridge.h \
    src/ImageSetScanner.h
