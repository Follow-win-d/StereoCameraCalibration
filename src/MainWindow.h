#pragma once

#include "CalibrationService.h"

#include <QCheckBox>
#include <QComboBox>
#include <QDoubleSpinBox>
#include <QLabel>
#include <QLineEdit>
#include <QMainWindow>
#include <QPlainTextEdit>
#include <QPushButton>
#include <QSpinBox>
#include <QTableWidget>

namespace calibapp
{
class MainWindow : public QMainWindow
{
public:
    explicit MainWindow(QWidget* parent = nullptr);

private:
    UiRequest makeRequest() const;
    void browseFolder(QLineEdit* target);
    void browsePosePath();
    void refreshScanSummary();
    void runCornerDetection();
    void runCalibration();
    void populateTable(const CalibrationResult& result);
    void showFramePreview(int row);
    void setPreviewImages(const cv::Mat& left, const cv::Mat& right);
    void setResultText(const CalibrationResult& result);
    void appendLog(const QString& text);

    CalibrationService service_;
    CalibrationResult lastResult_;

    QLineEdit* leftFolderEdit_ = nullptr;
    QLineEdit* rightFolderEdit_ = nullptr;
    QLineEdit* posePathEdit_ = nullptr;
    QLineEdit* outputFolderEdit_ = nullptr;
    QSpinBox* rowsSpin_ = nullptr;
    QSpinBox* colsSpin_ = nullptr;
    QDoubleSpinBox* squareSpin_ = nullptr;
    QComboBox* robotPoseTypeCombo_ = nullptr;
    QCheckBox* saveYamlCheck_ = nullptr;
    QCheckBox* saveTxtCheck_ = nullptr;
    QLabel* summaryLabel_ = nullptr;
    QLabel* leftPreviewLabel_ = nullptr;
    QLabel* rightPreviewLabel_ = nullptr;
    QTableWidget* frameTable_ = nullptr;
    QPlainTextEdit* resultText_ = nullptr;
    QPlainTextEdit* logText_ = nullptr;
};
}
