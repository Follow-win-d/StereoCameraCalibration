#pragma once

#include "CalibrationCore.h"
#include "ImageSetScanner.h"

#include <QString>

namespace calibapp
{
struct UiRequest
{
    QString leftFolder;
    QString rightFolder;
    QString posePath;
    QString outputFolder;
    int boardRows = 11;
    int boardColumns = 8;
    double squareSizeMm = 3.0;
    PoseType robotPoseType = PoseType::RokaeAbcXyz;
    bool saveYaml = true;
    bool saveText = true;
};

class CalibrationService
{
public:
    ScanResult scanInputs(const UiRequest& request) const;
    CalibrationResult detectCorners(const UiRequest& request, QString& errorMessage) const;
    CalibrationResult runCalibration(const UiRequest& request, QString& errorMessage) const;
    bool saveOutputs(const UiRequest& request, const CalibrationResult& result, QString& errorMessage) const;

private:
    CalibrationOptions makeOptions(const UiRequest& request) const;
    std::vector<FrameInput> makeFrames(const ScanResult& scan, QString& errorMessage) const;
    std::vector<RobotPose> readRobotPoses(
        const ScanResult& scan,
        PoseType poseType,
        QString& errorMessage) const;
};
}
