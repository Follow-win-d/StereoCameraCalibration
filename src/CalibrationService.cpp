#include "CalibrationService.h"

#include <QDir>
#include <QFileInfo>

namespace calibapp
{
ScanResult CalibrationService::scanInputs(const UiRequest& request) const
{
    return ImageSetScanner::scan(request.leftFolder, request.rightFolder, request.posePath);
}

CalibrationResult CalibrationService::detectCorners(const UiRequest& request, QString& errorMessage) const
{
    errorMessage.clear();
    const ScanResult scan = scanInputs(request);
    std::vector<FrameInput> frames = makeFrames(scan);
    if (frames.empty())
    {
        errorMessage = "没有有效的图像帧。";
        return {};
    }
    return CalibrationCore::detectCorners(makeOptions(request), frames);
}

CalibrationResult CalibrationService::runCalibration(const UiRequest& request, QString& errorMessage) const
{
    errorMessage.clear();
    const ScanResult scan = scanInputs(request);
    std::vector<FrameInput> frames = makeFrames(scan);
    if (frames.empty())
    {
        errorMessage = "没有有效的图像帧。";
        return {};
    }

    std::vector<RobotPose> robotPoses;
    if (!scan.poseFile.isEmpty())
    {
        robotPoses = readRobotPoses(scan, errorMessage);
        if (!errorMessage.isEmpty())
        {
            return {};
        }
    }

    CalibrationResult result = CalibrationCore::run(makeOptions(request), frames, robotPoses);
    QString saveError;
    if (!saveOutputs(request, result, saveError))
    {
        result.logs.push_back(saveError.toStdString());
    }
    return result;
}

bool CalibrationService::saveOutputs(const UiRequest& request, const CalibrationResult& result, QString& errorMessage) const
{
    errorMessage.clear();
    if (request.outputFolder.trimmed().isEmpty())
    {
        return true;
    }

    QDir dir(request.outputFolder);
    if (!dir.exists() && !dir.mkpath("."))
    {
        errorMessage = "无法创建输出文件夹。";
        return false;
    }

    std::string coreError;
    if (request.saveYaml)
    {
        const QString path = dir.absoluteFilePath("calibration_result.yml");
        if (!CalibrationCore::saveOpenCvYaml(path.toStdString(), result, coreError))
        {
            errorMessage = QString::fromStdString(coreError);
            return false;
        }
    }

    if (request.saveText)
    {
        const QString path = dir.absoluteFilePath("calibration_report.txt");
        if (!CalibrationCore::saveTextReport(path.toStdString(), makeOptions(request), result, coreError))
        {
            errorMessage = QString::fromStdString(coreError);
            return false;
        }
    }
    return true;
}

CalibrationOptions CalibrationService::makeOptions(const UiRequest& request) const
{
    CalibrationOptions options;
    options.boardRows = request.boardRows;
    options.boardColumns = request.boardColumns;
    options.squareWidth = request.squareSizeMm;
    options.squareHeight = request.squareSizeMm;
    options.useStereoRectificationForHandEye = request.useStereoRectification;
    return options;
}

std::vector<FrameInput> CalibrationService::makeFrames(const ScanResult& scan) const
{
    std::vector<FrameInput> frames;
    const int count = std::max(scan.leftImages.size(), scan.rightImages.size());
    frames.reserve(static_cast<size_t>(count));
    for (int i = 0; i < count; ++i)
    {
        FrameInput frame;
        frame.displayIndex = i + 1;
        if (i < scan.leftImages.size())
        {
            frame.leftPath = scan.leftImages[i].toStdString();
        }
        if (i < scan.rightImages.size())
        {
            frame.rightPath = scan.rightImages[i].toStdString();
        }
        frames.push_back(frame);
    }
    return frames;
}

std::vector<RobotPose> CalibrationService::readRobotPoses(const ScanResult& scan, QString& errorMessage) const
{
    std::vector<RobotPose> poses;
    std::string coreError;
    if (!CalibrationCore::readRobotPoses(scan.poseFile.toStdString(), PoseType::RpyXyz, poses, coreError))
    {
        errorMessage = QString::fromStdString(coreError);
    }
    return poses;
}
}
