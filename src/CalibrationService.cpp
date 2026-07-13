#include "CalibrationService.h"

#include <QDir>
#include <QFileInfo>
#include <QRegularExpression>

#include <set>

namespace calibapp
{
namespace
{
int trailingFrameNumber(const QString& path)
{
    const QString baseName = QFileInfo(path).completeBaseName();
    const QRegularExpression re("(\\d+)(?!.*\\d)");
    const QRegularExpressionMatch match = re.match(baseName);
    return match.hasMatch() ? match.captured(1).toInt() : -1;
}
}

ScanResult CalibrationService::scanInputs(const UiRequest& request) const
{
    return ImageSetScanner::scan(request.leftFolder, request.rightFolder, request.posePath);
}

CalibrationResult CalibrationService::detectCorners(const UiRequest& request, QString& errorMessage) const
{
    errorMessage.clear();
    const ScanResult scan = scanInputs(request);
    if (!request.rightFolder.trimmed().isEmpty() && scan.rightImages.isEmpty())
    {
        errorMessage = "已选择右相机文件夹，但未找到右相机图像。";
        return {};
    }
    std::vector<FrameInput> frames = makeFrames(scan, errorMessage);
    if (!errorMessage.isEmpty())
    {
        return {};
    }
    if (frames.empty())
    {
        errorMessage = "没有有效的图像帧。";
        return {};
    }
    try
    {
        return CalibrationCore::detectCorners(makeOptions(request), frames);
    }
    catch (const cv::Exception& ex)
    {
        errorMessage = "OpenCV 角点检测异常：" + QString::fromUtf8(ex.what());
        return {};
    }
}

CalibrationResult CalibrationService::runCalibration(const UiRequest& request, QString& errorMessage) const
{
    errorMessage.clear();
    const ScanResult scan = scanInputs(request);
    if (!request.rightFolder.trimmed().isEmpty() && scan.rightImages.isEmpty())
    {
        errorMessage = "已选择右相机文件夹，但未找到右相机图像。";
        return {};
    }
    std::vector<FrameInput> frames = makeFrames(scan, errorMessage);
    if (!errorMessage.isEmpty())
    {
        return {};
    }
    if (frames.empty())
    {
        errorMessage = "没有有效的图像帧。";
        return {};
    }

    std::vector<RobotPose> robotPoses;
    if (!request.posePath.trimmed().isEmpty() && scan.poseFile.isEmpty())
    {
        errorMessage = "已选择机器人位姿路径，但未找到可读取的 TXT/CSV 位姿文件。";
        return {};
    }
    if (!scan.poseFile.isEmpty())
    {
        for (size_t i = 1; i < frames.size(); ++i)
        {
            if (frames[i].displayIndex != frames[i - 1].displayIndex + 1)
            {
                errorMessage = "图像数字帧号不连续，而当前位姿文件没有独立帧ID。请补齐缺失图像或重新导出严格逐帧对应的位姿。";
                return {};
            }
        }
        robotPoses = readRobotPoses(scan, request.robotPoseType, errorMessage);
        if (!errorMessage.isEmpty())
        {
            return {};
        }
        if (robotPoses.size() != frames.size())
        {
            errorMessage = QString("机器人位姿数量（%1）与左图数量（%2）不一致。请按相同帧号逐行对应，软件不会截断或错位配对。")
                .arg(robotPoses.size())
                .arg(frames.size());
            return {};
        }
    }

    CalibrationResult result;
    try
    {
        result = CalibrationCore::run(makeOptions(request), frames, robotPoses);
    }
    catch (const cv::Exception& ex)
    {
        errorMessage = "OpenCV 标定异常：" + QString::fromUtf8(ex.what());
        return {};
    }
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
        const QString fileName = result.success
            ? "calibration_result.yml"
            : "calibration_result_failed_candidate.yml";
        const QString path = dir.absoluteFilePath(fileName);
        if (!CalibrationCore::saveOpenCvYaml(path.toStdString(), makeOptions(request), result, coreError))
        {
            errorMessage = QString::fromStdString(coreError);
            return false;
        }
    }

    if (request.saveText)
    {
        const QString fileName = result.success
            ? "calibration_report.txt"
            : "calibration_report_failed_candidate.txt";
        const QString path = dir.absoluteFilePath(fileName);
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
    options.robotPoseType = request.robotPoseType;
    return options;
}

std::vector<FrameInput> CalibrationService::makeFrames(const ScanResult& scan, QString& errorMessage) const
{
    std::vector<FrameInput> frames;
    errorMessage.clear();
    if (scan.leftImages.isEmpty())
    {
        errorMessage = "未找到左相机图像。";
        return frames;
    }
    if (!scan.rightImages.isEmpty() && scan.leftImages.size() != scan.rightImages.size())
    {
        errorMessage = QString("左右图数量不一致：左图 %1 张，右图 %2 张。请检查缺失或重复帧。")
            .arg(scan.leftImages.size())
            .arg(scan.rightImages.size());
        return frames;
    }

    const int count = scan.leftImages.size();
    frames.reserve(static_cast<size_t>(count));
    std::set<int> leftIds;
    std::set<int> rightIds;
    for (int i = 0; i < count; ++i)
    {
        FrameInput frame;
        const int leftId = trailingFrameNumber(scan.leftImages[i]);
        const int rightId = i < scan.rightImages.size() ? trailingFrameNumber(scan.rightImages[i]) : -1;
        if (leftId >= 0 && !leftIds.insert(leftId).second)
        {
            errorMessage = QString("左图存在重复帧号：%1。").arg(leftId);
            return {};
        }
        if (rightId >= 0 && !rightIds.insert(rightId).second)
        {
            errorMessage = QString("右图存在重复帧号：%1。").arg(rightId);
            return {};
        }
        if (i < scan.rightImages.size() && ((leftId >= 0) != (rightId >= 0)))
        {
            errorMessage = QString("左右图文件名的数字帧号格式不一致：%1 与 %2。")
                .arg(QFileInfo(scan.leftImages[i]).fileName())
                .arg(QFileInfo(scan.rightImages[i]).fileName());
            return {};
        }
        if (i < scan.rightImages.size() && leftId >= 0 && rightId >= 0 && leftId != rightId)
        {
            errorMessage = QString("左右图帧号不匹配：%1 与 %2。")
                .arg(QFileInfo(scan.leftImages[i]).fileName())
                .arg(QFileInfo(scan.rightImages[i]).fileName());
            return {};
        }
        frame.displayIndex = leftId >= 0 ? leftId : i + 1;
        frame.leftPath = scan.leftImages[i].toStdString();
        if (i < scan.rightImages.size())
        {
            frame.rightPath = scan.rightImages[i].toStdString();
        }
        frames.push_back(frame);
    }
    return frames;
}

std::vector<RobotPose> CalibrationService::readRobotPoses(
    const ScanResult& scan,
    PoseType poseType,
    QString& errorMessage) const
{
    std::vector<RobotPose> poses;
    std::string coreError;
    if (!CalibrationCore::readRobotPoses(scan.poseFile.toStdString(), poseType, poses, coreError))
    {
        errorMessage = QString::fromStdString(coreError);
    }
    return poses;
}
}
