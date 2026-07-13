#include "CalibrationCore.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iomanip>
#include <limits>
#include <numeric>
#include <sstream>

namespace calibapp
{
namespace
{
struct ErrorStats
{
    double mean = 0.0;
    double stddev = 0.0;
    double maxValue = 0.0;
};

struct HandEyeQuality
{
    bool valid = false;
    size_t pairCount = 0;
    ErrorStats transStats;
    ErrorStats rotStats;
    std::vector<double> frameTransMean;
    std::vector<double> frameRotMean;
};

struct MotionDiversity
{
    bool passed = false;
    double maxRelativeRotationDeg = 0.0;
    double maxAxisSeparationDeg = 0.0;
};

void addLog(CalibrationResult& result, const std::string& line)
{
    result.logs.push_back(line);
}

cv::Size boardSizeFromOptions(const CalibrationOptions& options)
{
    return cv::Size(options.boardColumns, options.boardRows);
}

std::vector<cv::Point3f> buildChessboardObjectPoints(cv::Size boardSize, double squareWidth, double squareHeight)
{
    std::vector<cv::Point3f> objectPoints;
    objectPoints.reserve(static_cast<size_t>(boardSize.width) * boardSize.height);
    for (int row = 0; row < boardSize.height; ++row)
    {
        for (int col = 0; col < boardSize.width; ++col)
        {
            objectPoints.emplace_back(
                static_cast<float>(col * squareWidth),
                static_cast<float>(row * squareHeight),
                0.0f);
        }
    }
    return objectPoints;
}

bool disambiguateChessboardCornerOrder(
    const cv::Mat& gray,
    cv::Size boardSize,
    std::vector<cv::Point2f>& corners,
    bool& reversed)
{
    reversed = false;
    if (gray.empty() || boardSize.width < 2 || boardSize.height < 2 ||
        corners.size() != static_cast<size_t>(boardSize.area()))
    {
        return false;
    }

    // A 180-degree reversal swaps these two inner cells. They have opposite
    // colors only when rows + columns is odd, which gives a deterministic
    // board origin without assuming that the cameras are nearly parallel.
    if ((boardSize.width + boardSize.height) % 2 == 0)
    {
        return false;
    }

    const int width = boardSize.width;
    const double horizontalPitch = cv::norm(corners[1] - corners[0]);
    const double verticalPitch = cv::norm(corners[width] - corners[0]);
    int patchSide = static_cast<int>(std::round(std::min(horizontalPitch, verticalPitch) * 0.18));
    patchSide = std::max(5, std::min(31, patchSide));
    if (patchSide % 2 == 0)
    {
        ++patchSide;
    }

    const auto cellMean = [&](int row, int col, double& value)
    {
        const int topLeft = row * width + col;
        const cv::Point2f center =
            (corners[topLeft] + corners[topLeft + 1] +
             corners[topLeft + width] + corners[topLeft + width + 1]) * 0.25f;
        cv::Mat patch;
        cv::getRectSubPix(gray, cv::Size(patchSide, patchSide), center, patch);
        if (patch.empty())
        {
            return false;
        }
        value = cv::mean(patch)[0];
        return true;
    };

    const int cellRows = boardSize.height - 1;
    const int cellCols = boardSize.width - 1;
    int positiveVotes = 0;
    int negativeVotes = 0;
    for (int row = 0; row < cellRows; ++row)
    {
        for (int col = 0; col < cellCols; ++col)
        {
            const int oppositeRow = cellRows - 1 - row;
            const int oppositeCol = cellCols - 1 - col;
            const int index = row * cellCols + col;
            const int oppositeIndex = oppositeRow * cellCols + oppositeCol;
            if (index >= oppositeIndex)
            {
                continue;
            }

            double currentMean = 0.0;
            double oppositeMean = 0.0;
            if (!cellMean(row, col, currentMean) ||
                !cellMean(oppositeRow, oppositeCol, oppositeMean))
            {
                continue;
            }

            const double signedContrast = (row + col) % 2 == 0
                ? oppositeMean - currentMean
                : currentMean - oppositeMean;
            if (std::fabs(signedContrast) < 15.0)
            {
                continue;
            }
            if (signedContrast > 0.0)
            {
                ++positiveVotes;
            }
            else
            {
                ++negativeVotes;
            }
        }
    }

    const int validVotes = positiveVotes + negativeVotes;
    const int winningVotes = std::max(positiveVotes, negativeVotes);
    if (validVotes < 5 || winningVotes < static_cast<int>(std::ceil(validVotes * 0.7)))
    {
        return false;
    }

    // Canonical origin: the cell immediately inside corner zero is dark.
    if (negativeVotes > positiveVotes)
    {
        std::reverse(corners.begin(), corners.end());
        reversed = true;
    }
    return true;
}

bool findChessboardCornersRobust(
    const cv::Mat& image,
    cv::Size boardSize,
    cv::Size searchWindow,
    std::vector<cv::Point2f>& corners,
    bool* orderReversed = nullptr,
    bool* orderResolved = nullptr)
{
    corners.clear();
    if (orderReversed)
    {
        *orderReversed = false;
    }
    if (orderResolved)
    {
        *orderResolved = false;
    }
    if (image.empty())
    {
        return false;
    }

    cv::Mat gray;
    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        gray = image;
    }

    bool found = false;
#if CV_VERSION_MAJOR >= 4
    found = cv::findChessboardCornersSB(gray, boardSize, corners, cv::CALIB_CB_NORMALIZE_IMAGE);
#endif

    if (!found)
    {
        const int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FILTER_QUADS;
        found = cv::findChessboardCorners(gray, boardSize, corners, flags);
        if (!found)
        {
            return false;
        }

        cv::cornerSubPix(
            gray,
            corners,
            searchWindow,
            cv::Size(-1, -1),
            cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 60, 1e-4));
    }

    bool reversed = false;
    const bool resolved = disambiguateChessboardCornerOrder(gray, boardSize, corners, reversed);
    if (orderReversed)
    {
        *orderReversed = reversed;
    }
    if (orderResolved)
    {
        *orderResolved = resolved;
    }
    return true;
}

double computeReprojectionRms(
    const std::vector<cv::Point3f>& objectPoints,
    const std::vector<cv::Point2f>& imagePoints,
    const cv::Mat& rvec,
    const cv::Mat& tvec,
    const cv::Mat& cameraMatrix,
    const cv::Mat& distCoeffs)
{
    if (objectPoints.empty() || imagePoints.empty() || objectPoints.size() != imagePoints.size())
    {
        return std::numeric_limits<double>::infinity();
    }

    std::vector<cv::Point2f> projected;
    cv::projectPoints(objectPoints, rvec, tvec, cameraMatrix, distCoeffs, projected);
    double sumSq = 0.0;
    for (size_t i = 0; i < imagePoints.size(); ++i)
    {
        const cv::Point2f diff = imagePoints[i] - projected[i];
        sumSq += diff.x * diff.x + diff.y * diff.y;
    }
    return std::sqrt(sumSq / static_cast<double>(imagePoints.size()));
}

ErrorStats calcStats(const std::vector<double>& values)
{
    ErrorStats stats;
    if (values.empty())
    {
        return stats;
    }

    stats.mean = std::accumulate(values.begin(), values.end(), 0.0) / values.size();
    double sq = 0.0;
    for (double value : values)
    {
        const double diff = value - stats.mean;
        sq += diff * diff;
    }
    stats.stddev = std::sqrt(sq / values.size());
    stats.maxValue = *std::max_element(values.begin(), values.end());
    return stats;
}

double rotationAngleDeg(const cv::Mat& rotation)
{
    cv::Mat rvec;
    cv::Rodrigues(rotation, rvec);
    return cv::norm(rvec) * 180.0 / CV_PI;
}

cv::Mat makeHomogeneous(const cv::Mat& rotation, const cv::Mat& translation)
{
    cv::Mat T = cv::Mat::eye(4, 4, CV_64F);
    rotation.copyTo(T(cv::Rect(0, 0, 3, 3)));
    translation.reshape(1, 3).copyTo(T(cv::Rect(3, 0, 1, 3)));
    return T;
}

HandEyeQuality evaluateHandEyeFixedTargetConsistency(
    const std::vector<cv::Mat>& R_gripper,
    const std::vector<cv::Mat>& t_gripper,
    const std::vector<cv::Mat>& R_target,
    const std::vector<cv::Mat>& t_target,
    const cv::Mat& R_cam2gripper,
    const cv::Mat& t_cam2gripper)
{
    HandEyeQuality quality;
    const size_t n = R_gripper.size();
    if (n < 2 || n != t_gripper.size() || n != R_target.size() || n != t_target.size())
    {
        return quality;
    }

    const cv::Mat T_gripper_cam = makeHomogeneous(R_cam2gripper, t_cam2gripper);
    std::vector<cv::Mat> T_base_target;
    T_base_target.reserve(n);

    for (size_t i = 0; i < n; ++i)
    {
        const cv::Mat T_base_gripper = makeHomogeneous(R_gripper[i], t_gripper[i]);
        const cv::Mat T_cam_target = makeHomogeneous(R_target[i], t_target[i]);
        T_base_target.push_back(T_base_gripper * T_gripper_cam * T_cam_target);
    }

    std::vector<double> pairTrans;
    std::vector<double> pairRot;
    std::vector<double> frameTransSum(n, 0.0);
    std::vector<double> frameRotSum(n, 0.0);
    std::vector<int> frameCount(n, 0);

    for (size_t i = 0; i + 1 < n; ++i)
    {
        for (size_t j = i + 1; j < n; ++j)
        {
            const cv::Mat diff = T_base_target[i].inv() * T_base_target[j];
            const cv::Mat tDiff = diff(cv::Rect(3, 0, 1, 3));
            const cv::Mat rDiff = diff(cv::Rect(0, 0, 3, 3));
            const double transErr = cv::norm(tDiff);
            const double rotErr = rotationAngleDeg(rDiff);

            pairTrans.push_back(transErr);
            pairRot.push_back(rotErr);
            frameTransSum[i] += transErr;
            frameTransSum[j] += transErr;
            frameRotSum[i] += rotErr;
            frameRotSum[j] += rotErr;
            ++frameCount[i];
            ++frameCount[j];
        }
    }

    quality.pairCount = pairTrans.size();
    quality.transStats = calcStats(pairTrans);
    quality.rotStats = calcStats(pairRot);
    quality.frameTransMean.assign(n, 0.0);
    quality.frameRotMean.assign(n, 0.0);
    for (size_t i = 0; i < n; ++i)
    {
        if (frameCount[i] > 0)
        {
            quality.frameTransMean[i] = frameTransSum[i] / frameCount[i];
            quality.frameRotMean[i] = frameRotSum[i] / frameCount[i];
        }
    }
    quality.valid = !pairTrans.empty();
    return quality;
}

double computeMeanEpipolarErrorPx(
    const std::vector<std::vector<cv::Point2f>>& leftPoints,
    const std::vector<std::vector<cv::Point2f>>& rightPoints,
    const cv::Mat& fundamental,
    const cv::Mat& leftCameraMatrix,
    const cv::Mat& leftDistCoeffs,
    const cv::Mat& rightCameraMatrix,
    const cv::Mat& rightDistCoeffs,
    std::vector<double>* frameErrors = nullptr)
{
    if (leftPoints.empty() || leftPoints.size() != rightPoints.size() || fundamental.empty())
    {
        return std::numeric_limits<double>::infinity();
    }

    double totalErr = 0.0;
    size_t totalCount = 0;
    if (frameErrors)
    {
        frameErrors->clear();
    }
    for (size_t i = 0; i < leftPoints.size(); ++i)
    {
        std::vector<cv::Point2f> undistortedLeft;
        std::vector<cv::Point2f> undistortedRight;
        cv::undistortPoints(leftPoints[i], undistortedLeft, leftCameraMatrix, leftDistCoeffs,
            cv::noArray(), leftCameraMatrix);
        cv::undistortPoints(rightPoints[i], undistortedRight, rightCameraMatrix, rightDistCoeffs,
            cv::noArray(), rightCameraMatrix);

        std::vector<cv::Vec3f> linesInRight;
        std::vector<cv::Vec3f> linesInLeft;
        cv::computeCorrespondEpilines(undistortedLeft, 1, fundamental, linesInRight);
        cv::computeCorrespondEpilines(undistortedRight, 2, fundamental, linesInLeft);

        double frameTotal = 0.0;
        for (size_t j = 0; j < undistortedLeft.size(); ++j)
        {
            const cv::Vec3f lr = linesInRight[j];
            const cv::Vec3f ll = linesInLeft[j];
            const double errR = std::fabs(lr[0] * undistortedRight[j].x + lr[1] * undistortedRight[j].y + lr[2]) /
                std::sqrt(lr[0] * lr[0] + lr[1] * lr[1]);
            const double errL = std::fabs(ll[0] * undistortedLeft[j].x + ll[1] * undistortedLeft[j].y + ll[2]) /
                std::sqrt(ll[0] * ll[0] + ll[1] * ll[1]);
            const double error = 0.5 * (errL + errR);
            totalErr += error;
            frameTotal += error;
            ++totalCount;
        }
        if (frameErrors)
        {
            frameErrors->push_back(undistortedLeft.empty()
                ? std::numeric_limits<double>::infinity()
                : frameTotal / static_cast<double>(undistortedLeft.size()));
        }
    }

    return totalCount > 0 ? totalErr / static_cast<double>(totalCount) : std::numeric_limits<double>::infinity();
}

cv::Mat rotationXDeg(double angle)
{
    const double value = angle * CV_PI / 180.0;
    return (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, std::cos(value), -std::sin(value),
        0, std::sin(value), std::cos(value));
}

cv::Mat rotationYDeg(double angle)
{
    const double value = angle * CV_PI / 180.0;
    return (cv::Mat_<double>(3, 3) <<
        std::cos(value), 0, std::sin(value),
        0, 1, 0,
        -std::sin(value), 0, std::cos(value));
}

cv::Mat rotationZDeg(double angle)
{
    const double value = angle * CV_PI / 180.0;
    return (cv::Mat_<double>(3, 3) <<
        std::cos(value), -std::sin(value), 0,
        std::sin(value), std::cos(value), 0,
        0, 0, 1);
}

cv::Mat angleToRotationMatrix(double a, double b, double c, PoseType type)
{
    if (type == PoseType::KukaAbcZyx)
    {
        // KUKA: A/B/C rotate about Z/Y/X respectively.
        return rotationZDeg(a) * rotationYDeg(b) * rotationXDeg(c);
    }

    // Rokae: A/B/C rotate about X/Y/Z respectively.
    return rotationZDeg(c) * rotationYDeg(b) * rotationXDeg(a);
}

const char* poseTypeName(PoseType type)
{
    return type == PoseType::KukaAbcZyx ? "KukaAbcZyx" : "RokaeAbcXyz";
}

const char* poseRotationFormula(PoseType type)
{
    return type == PoseType::KukaAbcZyx
        ? "Rz(A)*Ry(B)*Rx(C)"
        : "Rz(C)*Ry(B)*Rx(A)";
}

double laplacianVariance(const cv::Mat& image)
{
    if (image.empty())
    {
        return 0.0;
    }
    cv::Mat gray;
    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        gray = image;
    }
    cv::Mat lap;
    cv::Laplacian(gray, lap, CV_64F);
    cv::Scalar mean;
    cv::Scalar stddev;
    cv::meanStdDev(lap, mean, stddev);
    return stddev[0] * stddev[0];
}

double meanIntensity(const cv::Mat& image)
{
    if (image.empty())
    {
        return 0.0;
    }
    cv::Mat gray;
    if (image.channels() == 3)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGR2GRAY);
    }
    else if (image.channels() == 4)
    {
        cv::cvtColor(image, gray, cv::COLOR_BGRA2GRAY);
    }
    else
    {
        gray = image;
    }
    return cv::mean(gray)[0];
}

bool isQualitySuspicious(double blur, double mean)
{
    return blur < 25.0 || mean < 25.0 || mean > 245.0;
}

cv::Mat drawCornerPreview(const cv::Mat& image, cv::Size boardSize, const std::vector<cv::Point2f>& corners, bool found)
{
    if (image.empty())
    {
        return cv::Mat();
    }
    cv::Mat preview;
    if (image.channels() == 1)
    {
        cv::cvtColor(image, preview, cv::COLOR_GRAY2BGR);
    }
    else
    {
        preview = image.clone();
    }
    cv::drawChessboardCorners(preview, boardSize, corners, found);
    if (found && !corners.empty())
    {
        cv::circle(preview, corners.front(), 10, cv::Scalar(0, 255, 0), -1);
        cv::circle(preview, corners.back(), 8, cv::Scalar(0, 0, 255), 2);
    }
    return preview;
}

void mergeRetakeIndex(CalibrationResult& result, int index)
{
    if (std::find(result.retakeFrameIndices.begin(), result.retakeFrameIndices.end(), index) == result.retakeFrameIndices.end())
    {
        result.retakeFrameIndices.push_back(index);
    }
}

FrameReport* findFrameReport(CalibrationResult& result, int displayIndex)
{
    for (FrameReport& report : result.frames)
    {
        if (report.displayIndex == displayIndex)
        {
            return &report;
        }
    }
    return nullptr;
}

void markFrameIssue(CalibrationResult& result, int displayIndex, const std::string& issue)
{
    mergeRetakeIndex(result, displayIndex);
    FrameReport* report = findFrameReport(result, displayIndex);
    if (!report)
    {
        return;
    }
    report->recommendedRetake = true;
    if (report->message == "正常")
    {
        report->message.clear();
    }
    if (!report->message.empty())
    {
        report->message += "；";
    }
    report->message += issue;
}

bool isFiniteMatrix(const cv::Mat& matrix)
{
    return !matrix.empty() && cv::checkRange(matrix);
}

MotionDiversity evaluateMotionDiversity(const std::vector<cv::Mat>& rotations)
{
    MotionDiversity result;
    std::vector<cv::Vec3d> axes;
    for (size_t i = 0; i + 1 < rotations.size(); ++i)
    {
        for (size_t j = i + 1; j < rotations.size(); ++j)
        {
            const cv::Mat relative = rotations[i].t() * rotations[j];
            cv::Mat rvec;
            cv::Rodrigues(relative, rvec);
            const double angleRad = cv::norm(rvec);
            const double angleDeg = angleRad * 180.0 / CV_PI;
            result.maxRelativeRotationDeg = std::max(result.maxRelativeRotationDeg, angleDeg);
            if (angleDeg >= 5.0 && angleRad > 1e-9)
            {
                axes.emplace_back(
                    rvec.at<double>(0) / angleRad,
                    rvec.at<double>(1) / angleRad,
                    rvec.at<double>(2) / angleRad);
            }
        }
    }

    for (size_t i = 0; i + 1 < axes.size(); ++i)
    {
        for (size_t j = i + 1; j < axes.size(); ++j)
        {
            const double dot = std::clamp(std::fabs(axes[i].dot(axes[j])), 0.0, 1.0);
            result.maxAxisSeparationDeg = std::max(
                result.maxAxisSeparationDeg,
                std::acos(dot) * 180.0 / CV_PI);
        }
    }
    result.passed = result.maxRelativeRotationDeg >= 15.0 && result.maxAxisSeparationDeg >= 15.0;
    return result;
}

bool hasRightImages(const std::vector<FrameInput>& frames)
{
    return std::any_of(frames.begin(), frames.end(), [](const FrameInput& frame)
    {
        return !frame.rightPath.empty();
    });
}

bool collectMonoData(
    CalibrationResult& result,
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames,
    bool leftCamera,
    std::vector<std::vector<cv::Point3f>>& objectPoints,
    std::vector<std::vector<cv::Point2f>>& imagePoints,
    cv::Size& imageSize,
    std::vector<int>& sourceFrameIndices)
{
    const cv::Size boardSize = boardSizeFromOptions(options);
    const std::vector<cv::Point3f> singleObjectPoints =
        buildChessboardObjectPoints(boardSize, options.squareWidth, options.squareHeight);

    for (size_t i = 0; i < frames.size(); ++i)
    {
        const std::string& path = leftCamera ? frames[i].leftPath : frames[i].rightPath;
        if (path.empty())
        {
            continue;
        }
        cv::Mat image = cv::imread(path, cv::IMREAD_COLOR);
        if (image.empty())
        {
            mergeRetakeIndex(result, frames[i].displayIndex);
            continue;
        }
        if (imageSize.width == 0)
        {
            imageSize = image.size();
        }
        if (image.size() != imageSize)
        {
            mergeRetakeIndex(result, frames[i].displayIndex);
            continue;
        }

        std::vector<cv::Point2f> corners;
        if (!findChessboardCornersRobust(image, boardSize, options.searchWindow, corners))
        {
            mergeRetakeIndex(result, frames[i].displayIndex);
            continue;
        }

        objectPoints.push_back(singleObjectPoints);
        imagePoints.push_back(corners);
        sourceFrameIndices.push_back(static_cast<int>(i));
    }
    return !imagePoints.empty();
}

MonoResult calibrateMonoFromPoints(
    const std::string& cameraName,
    const std::vector<std::vector<cv::Point3f>>& objectPoints,
    const std::vector<std::vector<cv::Point2f>>& imagePoints,
    cv::Size imageSize,
    double rmsThresholdPx,
    double frameRmsThresholdPx)
{
    MonoResult result;
    result.cameraName = cameraName;
    result.validFrames = static_cast<int>(imagePoints.size());
    if (imagePoints.size() < 5 || imageSize.width <= 0 || imageSize.height <= 0)
    {
        return result;
    }

    const cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-7);
    result.rms = cv::calibrateCamera(
        objectPoints,
        imagePoints,
        imageSize,
        result.cameraMatrix,
        result.distCoeffs,
        result.rvecs,
        result.tvecs,
        0,
        criteria);

    for (size_t i = 0; i < imagePoints.size(); ++i)
    {
        result.frameRms.push_back(computeReprojectionRms(
            objectPoints[i],
            imagePoints[i],
            result.rvecs[i],
            result.tvecs[i],
            result.cameraMatrix,
            result.distCoeffs));
    }
    const ErrorStats stats = calcStats(result.frameRms);
    result.meanFrameRms = stats.mean;
    result.maxFrameRms = stats.maxValue;
    result.success = isFiniteMatrix(result.cameraMatrix) &&
        isFiniteMatrix(result.distCoeffs) &&
        std::isfinite(result.rms) &&
        result.rms <= rmsThresholdPx &&
        std::isfinite(result.maxFrameRms) &&
        result.maxFrameRms <= frameRmsThresholdPx;
    return result;
}

void markHighReprojectionFrames(
    CalibrationResult& result,
    const std::vector<int>& sourceFrameIndices,
    const std::vector<double>& frameRms,
    const std::vector<FrameInput>& frames,
    bool leftCamera,
    double thresholdPx = 1.5)
{
    if (frameRms.empty())
    {
        return;
    }
    for (size_t i = 0; i < frameRms.size() && i < sourceFrameIndices.size(); ++i)
    {
        const int inputIndex = sourceFrameIndices[i];
        FrameReport* report = findFrameReport(result, frames[inputIndex].displayIndex);
        if (report)
        {
            if (leftCamera)
            {
                report->leftReprojectionRms = frameRms[i];
            }
            else
            {
                report->rightReprojectionRms = frameRms[i];
            }
        }
        if (!std::isfinite(frameRms[i]) || frameRms[i] > thresholdPx)
        {
            markFrameIssue(result, frames[inputIndex].displayIndex, "单目重投影 RMS 过高");
        }
    }
}

StereoResult calibrateStereo(
    CalibrationResult& aggregate,
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames)
{
    StereoResult result;
    const cv::Size boardSize = boardSizeFromOptions(options);
    const std::vector<cv::Point3f> singleObjectPoints =
        buildChessboardObjectPoints(boardSize, options.squareWidth, options.squareHeight);

    std::vector<std::vector<cv::Point3f>> objectPoints;
    std::vector<std::vector<cv::Point2f>> leftPoints;
    std::vector<std::vector<cv::Point2f>> rightPoints;
    std::vector<int> sourceIndices;
    cv::Size imageSize;

    for (size_t i = 0; i < frames.size(); ++i)
    {
        if (frames[i].leftPath.empty() || frames[i].rightPath.empty())
        {
            continue;
        }
        cv::Mat left = cv::imread(frames[i].leftPath, cv::IMREAD_COLOR);
        cv::Mat right = cv::imread(frames[i].rightPath, cv::IMREAD_COLOR);
        if (left.empty() || right.empty() || left.size() != right.size())
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }
        if (imageSize.width == 0)
        {
            imageSize = left.size();
        }
        if (left.size() != imageSize)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        std::vector<cv::Point2f> leftCorners;
        std::vector<cv::Point2f> rightCorners;
        bool leftReversed = false;
        bool rightReversed = false;
        bool leftResolved = false;
        bool rightResolved = false;
        const bool leftFound = findChessboardCornersRobust(
            left, boardSize, options.searchWindow, leftCorners, &leftReversed, &leftResolved);
        const bool rightFound = findChessboardCornersRobust(
            right, boardSize, options.searchWindow, rightCorners, &rightReversed, &rightResolved);
        if (!leftFound || !rightFound)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        objectPoints.push_back(singleObjectPoints);
        leftPoints.push_back(leftCorners);
        rightPoints.push_back(rightCorners);
        sourceIndices.push_back(static_cast<int>(i));
        if (leftResolved && rightResolved)
        {
            ++result.orderResolvedPairs;
        }
        if (rightReversed)
        {
            result.rightCornerOrderReversedIndices.push_back(frames[i].displayIndex);
        }
        if (leftResolved && rightResolved && leftReversed != rightReversed)
        {
            result.relativeCornerOrderAdjustedIndices.push_back(frames[i].displayIndex);
        }
        FrameReport* report = findFrameReport(aggregate, frames[i].displayIndex);
        if (report)
        {
            report->leftCornerOrderReversed = leftReversed;
            report->rightCornerOrderReversed = rightReversed;
            report->leftCornerOrderResolved = leftResolved;
            report->rightCornerOrderResolved = rightResolved;
        }
    }

    result.validPairs = static_cast<int>(objectPoints.size());
    result.imageSize = imageSize;
    if (objectPoints.size() < 8)
    {
        return result;
    }

    const cv::TermCriteria criteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 100, 1e-7);
    result.left.cameraName = "Left";
    result.right.cameraName = "Right";
    result.left.rms = cv::calibrateCamera(
        objectPoints, leftPoints, imageSize,
        result.left.cameraMatrix, result.left.distCoeffs,
        result.left.rvecs, result.left.tvecs, 0, criteria);
    result.right.rms = cv::calibrateCamera(
        objectPoints, rightPoints, imageSize,
        result.right.cameraMatrix, result.right.distCoeffs,
        result.right.rvecs, result.right.tvecs, 0, criteria);

    for (size_t i = 0; i < objectPoints.size(); ++i)
    {
        result.left.frameRms.push_back(computeReprojectionRms(
            objectPoints[i], leftPoints[i], result.left.rvecs[i], result.left.tvecs[i],
            result.left.cameraMatrix, result.left.distCoeffs));
        result.right.frameRms.push_back(computeReprojectionRms(
            objectPoints[i], rightPoints[i], result.right.rvecs[i], result.right.tvecs[i],
            result.right.cameraMatrix, result.right.distCoeffs));
    }
    const ErrorStats leftStats = calcStats(result.left.frameRms);
    const ErrorStats rightStats = calcStats(result.right.frameRms);
    result.left.meanFrameRms = leftStats.mean;
    result.left.maxFrameRms = leftStats.maxValue;
    result.left.validFrames = result.validPairs;
    result.left.success = isFiniteMatrix(result.left.cameraMatrix) &&
        isFiniteMatrix(result.left.distCoeffs) &&
        std::isfinite(result.left.rms) &&
        result.left.rms <= options.monoRmsThresholdPx &&
        result.left.maxFrameRms <= options.monoFrameRmsThresholdPx;
    result.right.meanFrameRms = rightStats.mean;
    result.right.maxFrameRms = rightStats.maxValue;
    result.right.validFrames = result.validPairs;
    result.right.success = isFiniteMatrix(result.right.cameraMatrix) &&
        isFiniteMatrix(result.right.distCoeffs) &&
        std::isfinite(result.right.rms) &&
        result.right.rms <= options.monoRmsThresholdPx &&
        result.right.maxFrameRms <= options.monoFrameRmsThresholdPx;

    result.stereoRms = cv::stereoCalibrate(
        objectPoints,
        leftPoints,
        rightPoints,
        result.left.cameraMatrix,
        result.left.distCoeffs,
        result.right.cameraMatrix,
        result.right.distCoeffs,
        imageSize,
        result.R,
        result.T,
        result.E,
        result.F,
        cv::CALIB_FIX_INTRINSIC,
        criteria);

    result.computed = isFiniteMatrix(result.R) && isFiniteMatrix(result.T) &&
        isFiniteMatrix(result.E) && isFiniteMatrix(result.F) && std::isfinite(result.stereoRms);
    std::vector<double> frameEpipolarErrors;
    if (result.computed)
    {
        result.meanEpipolarErrorPx = computeMeanEpipolarErrorPx(
            leftPoints,
            rightPoints,
            result.F,
            result.left.cameraMatrix,
            result.left.distCoeffs,
            result.right.cameraMatrix,
            result.right.distCoeffs,
            &frameEpipolarErrors);
        result.maxEpipolarErrorPx = calcStats(frameEpipolarErrors).maxValue;
        cv::stereoRectify(
            result.left.cameraMatrix,
            result.left.distCoeffs,
            result.right.cameraMatrix,
            result.right.distCoeffs,
            imageSize,
            result.R,
            result.T,
            result.R1,
            result.R2,
            result.P1,
            result.P2,
            result.Q,
            cv::CALIB_ZERO_DISPARITY);
    }

    const bool orderResolved = result.orderResolvedPairs == result.validPairs;
    result.success = result.computed && result.left.success && result.right.success &&
        orderResolved &&
        result.stereoRms <= options.stereoRmsThresholdPx &&
        std::isfinite(result.meanEpipolarErrorPx) &&
        result.meanEpipolarErrorPx <= options.epipolarErrorThresholdPx &&
        std::isfinite(result.maxEpipolarErrorPx) &&
        result.maxEpipolarErrorPx <= options.frameEpipolarErrorThresholdPx;
    if (!result.computed)
    {
        result.qualityMessage = "双目求解未返回有限矩阵";
    }
    else if (!orderResolved)
    {
        result.qualityMessage = "部分图像无法可靠确定棋盘180度方向；请使用一奇一偶内角点棋盘或带方向标记的标定板";
    }
    else if (!result.left.success || !result.right.success)
    {
        result.qualityMessage = "至少一个相机的单目 RMS 超过质量门限";
    }
    else if (result.stereoRms > options.stereoRmsThresholdPx ||
             result.meanEpipolarErrorPx > options.epipolarErrorThresholdPx ||
             result.maxEpipolarErrorPx > options.frameEpipolarErrorThresholdPx)
    {
        std::ostringstream message;
        message << "双目质量未通过：RMS=" << result.stereoRms
                << " px，平均/最大极线误差=" << result.meanEpipolarErrorPx
                << "/" << result.maxEpipolarErrorPx << " px";
        result.qualityMessage = message.str();
    }

    for (size_t i = 0; i < frameEpipolarErrors.size() && i < sourceIndices.size(); ++i)
    {
        const int inputIndex = sourceIndices[i];
        FrameReport* report = findFrameReport(aggregate, frames[inputIndex].displayIndex);
        if (report)
        {
            report->stereoEpipolarErrorPx = frameEpipolarErrors[i];
        }
        if (!std::isfinite(frameEpipolarErrors[i]) ||
            frameEpipolarErrors[i] > options.frameEpipolarErrorThresholdPx)
        {
            markFrameIssue(aggregate, frames[inputIndex].displayIndex, "双目极线误差过高");
        }
    }
    markHighReprojectionFrames(
        aggregate, sourceIndices, result.left.frameRms, frames, true, options.monoFrameRmsThresholdPx);
    markHighReprojectionFrames(
        aggregate, sourceIndices, result.right.frameRms, frames, false, options.monoFrameRmsThresholdPx);
    return result;
}

HandEyeResult calibrateHandEye(
    CalibrationResult& aggregate,
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames,
    const std::vector<RobotPose>& robotPoses,
    const MonoResult& monoLeft)
{
    HandEyeResult result;
    if (!monoLeft.success || robotPoses.size() < 3 || robotPoses.size() != frames.size())
    {
        result.qualityMessage = robotPoses.size() != frames.size()
            ? "机器人位姿数量与图像数量不一致"
            : "左相机内参无效或有效位姿少于3帧";
        return result;
    }

    cv::Size imageSize;
    for (const FrameInput& frame : frames)
    {
        if (!frame.leftPath.empty())
        {
            cv::Mat test = cv::imread(frame.leftPath, cv::IMREAD_COLOR);
            if (!test.empty())
            {
                imageSize = test.size();
                break;
            }
        }
    }
    if (imageSize.width <= 0)
    {
        return result;
    }

    // Hand-eye is defined in the original left-camera coordinate system.
    // Using stereo-rectified points here would return rectified-camera->flange
    // while the saved field is named original-camera->flange.
    result.usedStereoRectification = false;

    const cv::Size boardSize = boardSizeFromOptions(options);
    const std::vector<cv::Point3f> objectPoints =
        buildChessboardObjectPoints(boardSize, options.squareWidth, options.squareHeight);

    std::vector<cv::Mat> R_target2cam;
    std::vector<cv::Mat> t_target2cam;
    std::vector<cv::Mat> R_gripper_valid;
    std::vector<cv::Mat> t_gripper_valid;
    std::vector<int> sourceFrameIndices;
    const int nFrames = static_cast<int>(frames.size());

    for (int i = 0; i < nFrames; ++i)
    {
        if (frames[i].leftPath.empty())
        {
            continue;
        }
        cv::Mat image = cv::imread(frames[i].leftPath, cv::IMREAD_COLOR);
        if (image.empty() || image.size() != imageSize)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        std::vector<cv::Point2f> corners;
        bool cornerReversed = false;
        bool cornerResolved = false;
        if (!findChessboardCornersRobust(
                image,
                boardSize,
                options.searchWindow,
                corners,
                &cornerReversed,
                &cornerResolved))
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        FrameReport* report = findFrameReport(aggregate, frames[i].displayIndex);
        if (report)
        {
            report->leftCornerOrderReversed = cornerReversed;
            report->leftCornerOrderResolved = cornerResolved;
        }
        if (!cornerResolved)
        {
            markFrameIssue(aggregate, frames[i].displayIndex, "无法可靠确定棋盘180度方向");
            continue;
        }

        cv::Mat rvec;
        cv::Mat tvec;
        const bool pnpOk = cv::solvePnP(
            objectPoints,
            corners,
            monoLeft.cameraMatrix,
            monoLeft.distCoeffs,
            rvec,
            tvec,
            false,
            cv::SOLVEPNP_ITERATIVE);
        if (!pnpOk)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }
        const double pnpRms = computeReprojectionRms(
            objectPoints,
            corners,
            rvec,
            tvec,
            monoLeft.cameraMatrix,
            monoLeft.distCoeffs);
        if (report)
        {
            report->pnpReprojectionRms = pnpRms;
        }
        if (!std::isfinite(pnpRms) || pnpRms > 1.5)
        {
            markFrameIssue(aggregate, frames[i].displayIndex, "PnP重投影 RMS 过高");
            continue;
        }

        cv::Mat Rmat;
        cv::Rodrigues(rvec, Rmat);
        R_target2cam.push_back(Rmat);
        t_target2cam.push_back(tvec);
        R_gripper_valid.push_back(robotPoses[i].R_gripper2base);
        t_gripper_valid.push_back(robotPoses[i].t_gripper2base);
        sourceFrameIndices.push_back(i);

    }

    result.validFrames = static_cast<int>(R_target2cam.size());
    if (R_target2cam.size() < 3)
    {
        return result;
    }

    struct MethodCandidate
    {
        cv::HandEyeCalibrationMethod method;
        const char* name;
    };

    const std::vector<MethodCandidate> methods =
    {
        { cv::CALIB_HAND_EYE_DANIILIDIS, "DANIILIDIS" },
        { cv::CALIB_HAND_EYE_PARK, "PARK" },
        { cv::CALIB_HAND_EYE_HORAUD, "HORAUD" },
        { cv::CALIB_HAND_EYE_TSAI, "TSAI" },
        { cv::CALIB_HAND_EYE_ANDREFF, "ANDREFF" }
    };

    double bestScore = std::numeric_limits<double>::infinity();
    HandEyeQuality bestQuality;
    for (const MethodCandidate& method : methods)
    {
        cv::Mat candidateR;
        cv::Mat candidateT;
        try
        {
            cv::calibrateHandEye(
                R_gripper_valid,
                t_gripper_valid,
                R_target2cam,
                t_target2cam,
                candidateR,
                candidateT,
                method.method);
        }
        catch (const cv::Exception&)
        {
            continue;
        }

        if (candidateR.empty() || candidateT.empty())
        {
            continue;
        }
        const double det = cv::determinant(candidateR);
        if (std::fabs(det - 1.0) > 0.05)
        {
            continue;
        }

        const HandEyeQuality quality = evaluateHandEyeFixedTargetConsistency(
            R_gripper_valid,
            t_gripper_valid,
            R_target2cam,
            t_target2cam,
            candidateR,
            candidateT);
        if (!quality.valid)
        {
            continue;
        }

        const double score = quality.transStats.mean + 10.0 * quality.rotStats.mean;
        if (score < bestScore)
        {
            bestScore = score;
            result.methodName = method.name;
            result.R_cam2flange = candidateR.clone();
            result.t_cam2flange = candidateT.clone();
            result.score = score;
            result.transMean = quality.transStats.mean;
            result.transStd = quality.transStats.stddev;
            result.transMax = quality.transStats.maxValue;
            result.rotMeanDeg = quality.rotStats.mean;
            result.rotStdDeg = quality.rotStats.stddev;
            result.rotMaxDeg = quality.rotStats.maxValue;
            bestQuality = quality;
        }
    }

    if (!result.R_cam2flange.empty() && !result.t_cam2flange.empty())
    {
        result.T_cam2flange = makeHomogeneous(result.R_cam2flange, result.t_cam2flange);
        result.computed = isFiniteMatrix(result.R_cam2flange) &&
            isFiniteMatrix(result.t_cam2flange) &&
            isFiniteMatrix(result.T_cam2flange);
    }

    const MotionDiversity motion = evaluateMotionDiversity(R_gripper_valid);
    result.motionDiversityPassed = motion.passed;
    result.maxRelativeRotationDeg = motion.maxRelativeRotationDeg;
    result.maxRotationAxisSeparationDeg = motion.maxAxisSeparationDeg;
    result.success = result.computed && result.validFrames >= 8 && motion.passed &&
        result.transMean <= options.handEyeTranslationMeanThresholdMm &&
        result.transMax <= options.handEyeTranslationMaxThresholdMm &&
        result.rotMeanDeg <= options.handEyeRotationMeanThresholdDeg &&
        result.rotMaxDeg <= options.handEyeRotationMaxThresholdDeg;

    if (!result.computed)
    {
        result.qualityMessage = "手眼求解未返回有限矩阵";
    }
    else if (result.validFrames < 8)
    {
        result.qualityMessage = "手眼有效帧少于8帧";
    }
    else if (!motion.passed)
    {
        result.qualityMessage = "机器人旋转主要集中在单一轴，手眼标定不可观";
    }
    else if (!result.success)
    {
        std::ostringstream message;
        message << "手眼一致性未通过：平移均值/最大值="
                << result.transMean << "/" << result.transMax
                << " mm，旋转均值/最大值="
                << result.rotMeanDeg << "/" << result.rotMaxDeg << " deg";
        result.qualityMessage = message.str();
    }

    for (size_t i = 0; i < bestQuality.frameTransMean.size() && i < sourceFrameIndices.size(); ++i)
    {
        const int inputIndex = sourceFrameIndices[i];
        FrameReport* report = findFrameReport(aggregate, frames[inputIndex].displayIndex);
        if (report)
        {
            report->handEyeTranslationConsistencyMm = bestQuality.frameTransMean[i];
            report->handEyeRotationConsistencyDeg = bestQuality.frameRotMean[i];
        }
        if (bestQuality.frameTransMean[i] > options.handEyeTranslationMaxThresholdMm ||
            bestQuality.frameRotMean[i] > options.handEyeRotationMaxThresholdDeg)
        {
            markFrameIssue(aggregate, frames[inputIndex].displayIndex, "手眼位姿一致性过差");
        }
    }
    return result;
}

void appendMatrix(std::ostream& out, const std::string& name, const cv::Mat& mat)
{
    out << name << ":\n";
    if (mat.empty())
    {
        out << "  <empty>\n";
        return;
    }
    out << mat << "\n";
}
}

CalibrationResult CalibrationCore::detectCorners(
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames)
{
    CalibrationResult result;
    const cv::Size boardSize = boardSizeFromOptions(options);
    addLog(result, "开始检测棋盘格角点。");
    int unresolvedOrderCount = 0;
    int reversedOrderCount = 0;

    for (const FrameInput& frame : frames)
    {
        FrameReport report;
        report.displayIndex = frame.displayIndex;
        report.leftPath = frame.leftPath;
        report.rightPath = frame.rightPath;

        cv::Mat left;
        cv::Mat right;
        if (!frame.leftPath.empty())
        {
            left = cv::imread(frame.leftPath, cv::IMREAD_COLOR);
            report.leftLoaded = !left.empty();
            report.leftBlur = laplacianVariance(left);
            report.leftMean = meanIntensity(left);
            std::vector<cv::Point2f> corners;
            report.leftCornersFound = findChessboardCornersRobust(
                left,
                boardSize,
                options.searchWindow,
                corners,
                &report.leftCornerOrderReversed,
                &report.leftCornerOrderResolved);
            unresolvedOrderCount += report.leftCornersFound && !report.leftCornerOrderResolved ? 1 : 0;
            reversedOrderCount += report.leftCornerOrderReversed ? 1 : 0;
            report.leftPreview = drawCornerPreview(left, boardSize, corners, report.leftCornersFound);
        }
        if (!frame.rightPath.empty())
        {
            right = cv::imread(frame.rightPath, cv::IMREAD_COLOR);
            report.rightLoaded = !right.empty();
            report.rightBlur = laplacianVariance(right);
            report.rightMean = meanIntensity(right);
            std::vector<cv::Point2f> corners;
            report.rightCornersFound = findChessboardCornersRobust(
                right,
                boardSize,
                options.searchWindow,
                corners,
                &report.rightCornerOrderReversed,
                &report.rightCornerOrderResolved);
            unresolvedOrderCount += report.rightCornersFound && !report.rightCornerOrderResolved ? 1 : 0;
            reversedOrderCount += report.rightCornerOrderReversed ? 1 : 0;
            report.rightPreview = drawCornerPreview(right, boardSize, corners, report.rightCornersFound);
        }

        const bool leftBad = !frame.leftPath.empty() &&
            (!report.leftLoaded || !report.leftCornersFound || !report.leftCornerOrderResolved ||
             isQualitySuspicious(report.leftBlur, report.leftMean));
        const bool rightBad = !frame.rightPath.empty() &&
            (!report.rightLoaded || !report.rightCornersFound || !report.rightCornerOrderResolved ||
             isQualitySuspicious(report.rightBlur, report.rightMean));

        report.recommendedRetake = leftBad || rightBad;
        if (report.recommendedRetake)
        {
            mergeRetakeIndex(result, report.displayIndex);
        }
        report.message = report.recommendedRetake ? "请检查或重新拍摄此帧。" : "正常";
        result.frames.push_back(report);
    }

    if (reversedOrderCount > 0)
    {
        addLog(result, "已根据棋盘黑白格颜色自动统一180度方向。反向角点序列数量：" +
            std::to_string(reversedOrderCount));
    }
    if (unresolvedOrderCount > 0)
    {
        addLog(result, "警告：存在无法可靠确定180度方向的角点序列。请使用一奇一偶内角点棋盘或带方向标记的标定板。");
    }
    addLog(result, "棋盘格角点检测完成。");
    result.success = true;
    return result;
}

CalibrationResult CalibrationCore::run(
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames,
    const std::vector<RobotPose>& robotPoses)
{
    CalibrationResult result = detectCorners(options, frames);
    addLog(result, "开始执行标定。");

    if (frames.empty())
    {
        addLog(result, "未找到图像帧。");
        result.success = false;
        return result;
    }

    if (hasRightImages(frames))
    {
        addLog(result, "检测到双目输入，正在执行双目标定。");
        result.stereo = calibrateStereo(result, options, frames);
        if (result.stereo.computed)
        {
            result.monoLeft = result.stereo.left;
            result.monoRight = result.stereo.right;
        }
        if (result.stereo.success)
        {
            addLog(result, "双目标定完成且质量通过。");
        }
        else
        {
            addLog(result, "双目标定未通过质量检查：" +
                (result.stereo.qualityMessage.empty() ? std::string("有效图像对少于8对") : result.stereo.qualityMessage));
        }
    }

    if (!result.monoLeft.success)
    {
        addLog(result, "正在执行左相机单目标定。");
        std::vector<std::vector<cv::Point3f>> objectPoints;
        std::vector<std::vector<cv::Point2f>> imagePoints;
        cv::Size imageSize;
        std::vector<int> sourceFrameIndices;
        collectMonoData(result, options, frames, true, objectPoints, imagePoints, imageSize, sourceFrameIndices);
        result.monoLeft = calibrateMonoFromPoints(
            "Left", objectPoints, imagePoints, imageSize,
            options.monoRmsThresholdPx, options.monoFrameRmsThresholdPx);
        markHighReprojectionFrames(
            result, sourceFrameIndices, result.monoLeft.frameRms, frames, true,
            options.monoFrameRmsThresholdPx);
        if (result.monoLeft.success)
        {
            addLog(result, "左相机单目标定完成。");
        }
        else
        {
            addLog(result, "左相机单目标定失败或 RMS 超过质量门限。");
        }
    }

    if (!result.monoRight.success && hasRightImages(frames))
    {
        addLog(result, "正在执行右相机单目标定。");
        std::vector<std::vector<cv::Point3f>> objectPoints;
        std::vector<std::vector<cv::Point2f>> imagePoints;
        cv::Size imageSize;
        std::vector<int> sourceFrameIndices;
        collectMonoData(result, options, frames, false, objectPoints, imagePoints, imageSize, sourceFrameIndices);
        result.monoRight = calibrateMonoFromPoints(
            "Right", objectPoints, imagePoints, imageSize,
            options.monoRmsThresholdPx, options.monoFrameRmsThresholdPx);
        markHighReprojectionFrames(
            result, sourceFrameIndices, result.monoRight.frameRms, frames, false,
            options.monoFrameRmsThresholdPx);
        if (result.monoRight.success)
        {
            addLog(result, "右相机单目标定完成。");
        }
    }

    if (!robotPoses.empty())
    {
        addLog(result, "检测到机器人位姿，正在执行眼在手上手眼标定。");
        result.handEye = calibrateHandEye(result, options, frames, robotPoses, result.monoLeft);
        if (result.handEye.computed && result.stereo.computed && isFiniteMatrix(result.stereo.R1))
        {
            cv::Mat T_rawFromRectified = cv::Mat::eye(4, 4, CV_64F);
            const cv::Mat R_rawFromRectified = result.stereo.R1.t();
            R_rawFromRectified.copyTo(T_rawFromRectified(cv::Rect(0, 0, 3, 3)));
            result.handEye.T_rectifiedCam2flange =
                result.handEye.T_cam2flange * T_rawFromRectified;
            result.handEye.R_rectifiedCam2flange =
                result.handEye.T_rectifiedCam2flange(cv::Rect(0, 0, 3, 3)).clone();
            result.handEye.t_rectifiedCam2flange =
                result.handEye.T_rectifiedCam2flange(cv::Rect(3, 0, 1, 3)).clone();
        }
        if (result.handEye.success)
        {
            addLog(result, "手眼标定完成且质量通过。");
        }
        else
        {
            addLog(result, "手眼标定未通过质量检查：" +
                (result.handEye.qualityMessage.empty() ? std::string("求解失败") : result.handEye.qualityMessage));
        }
    }
    else
    {
        addLog(result, "未选择机器人位姿文件，已跳过手眼标定。");
    }

    std::sort(result.retakeFrameIndices.begin(), result.retakeFrameIndices.end());
    result.retakeFrameIndices.erase(
        std::unique(result.retakeFrameIndices.begin(), result.retakeFrameIndices.end()),
        result.retakeFrameIndices.end());

    const bool stereoRequired = hasRightImages(frames);
    const bool handEyeRequired = !robotPoses.empty();
    result.success = result.monoLeft.success &&
        (!stereoRequired || result.stereo.success) &&
        (!handEyeRequired || result.handEye.success);
    addLog(result, "标定流程结束。");
    return result;
}

bool CalibrationCore::readRobotPoses(
    const std::string& filePath,
    PoseType type,
    std::vector<RobotPose>& poses,
    std::string& errorMessage)
{
    poses.clear();
    std::ifstream file(filePath);
    if (!file.is_open())
    {
        errorMessage = "无法打开机器人位姿文件。";
        return false;
    }

    std::string line;
    int lineNumber = 0;
    while (std::getline(file, line))
    {
        ++lineNumber;
        for (char& ch : line)
        {
            if (ch == ',' || ch == ';' || ch == '\t')
            {
                ch = ' ';
            }
        }

        std::istringstream iss(line);
        double x = 0.0;
        double y = 0.0;
        double z = 0.0;
        double a = 0.0;
        double b = 0.0;
        double c = 0.0;
        if (!(iss >> x >> y >> z >> a >> b >> c))
        {
            continue;
        }

        RobotPose pose;
        pose.t_gripper2base = (cv::Mat_<double>(3, 1) << x, y, z);
        if (!std::isfinite(x) || !std::isfinite(y) || !std::isfinite(z) ||
            !std::isfinite(a) || !std::isfinite(b) || !std::isfinite(c))
        {
            errorMessage = "机器人位姿文件第 " + std::to_string(lineNumber) + " 行包含非有限数值。";
            poses.clear();
            return false;
        }
        pose.R_gripper2base = angleToRotationMatrix(a, b, c, type);
        poses.push_back(pose);
    }

    if (poses.empty())
    {
        errorMessage = "未找到有效的机器人位姿数据。";
        return false;
    }
    return true;
}

bool CalibrationCore::saveOpenCvYaml(
    const std::string& filePath,
    const CalibrationOptions& options,
    const CalibrationResult& result,
    std::string& errorMessage)
{
    cv::FileStorage fs(filePath, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML);
    if (!fs.isOpened())
    {
        errorMessage = "无法写入 YAML 文件。";
        return false;
    }

    fs << "SchemaVersion" << 2;
    fs << "OverallQualityPassed" << (result.success ? 1 : 0);
    fs << "RobotPoseConvention" << poseTypeName(options.robotPoseType);
    fs << "RobotRotationFormula" << poseRotationFormula(options.robotPoseType);
    fs << "RobotPoseTransformMeaning" << "RobotPoseFrameToReferenceFrame";
    fs << "HandEyeRawTransformMeaning" << "OriginalLeftCameraToRobotPoseFrame";
    fs << "LegacyCam2FlangeFieldNote" << "If input poses are TCP/end poses, legacy cam2flange fields mean camera-to-TCP/end";
    fs << "MonoRmsThresholdPx" << options.monoRmsThresholdPx;
    fs << "MonoFrameRmsThresholdPx" << options.monoFrameRmsThresholdPx;
    fs << "StereoRmsThresholdPx" << options.stereoRmsThresholdPx;
    fs << "EpipolarErrorThresholdPx" << options.epipolarErrorThresholdPx;
    fs << "FrameEpipolarErrorThresholdPx" << options.frameEpipolarErrorThresholdPx;
    fs << "HandEyeTranslationMeanThresholdMm" << options.handEyeTranslationMeanThresholdMm;
    fs << "HandEyeTranslationMaxThresholdMm" << options.handEyeTranslationMaxThresholdMm;
    fs << "HandEyeRotationMeanThresholdDeg" << options.handEyeRotationMeanThresholdDeg;
    fs << "HandEyeRotationMaxThresholdDeg" << options.handEyeRotationMaxThresholdDeg;

    if (result.monoLeft.success)
    {
        fs << "CameraMatrix_L" << result.monoLeft.cameraMatrix;
        fs << "DistCoeffs_L" << result.monoLeft.distCoeffs;
        fs << "LeftRMS" << result.monoLeft.rms;
        fs << "LeftMeanFrameRMS" << result.monoLeft.meanFrameRms;
        fs << "LeftMaxFrameRMS" << result.monoLeft.maxFrameRms;
    }
    if (result.monoRight.success)
    {
        fs << "CameraMatrix_R" << result.monoRight.cameraMatrix;
        fs << "DistCoeffs_R" << result.monoRight.distCoeffs;
        fs << "RightRMS" << result.monoRight.rms;
        fs << "RightMeanFrameRMS" << result.monoRight.meanFrameRms;
        fs << "RightMaxFrameRMS" << result.monoRight.maxFrameRms;
    }
    fs << "StereoComputed" << (result.stereo.computed ? 1 : 0);
    fs << "StereoQualityPassed" << (result.stereo.success ? 1 : 0);
    fs << "StereoQualityMessage" << result.stereo.qualityMessage;
    fs << "StereoValidPairs" << result.stereo.validPairs;
    fs << "StereoOrderResolvedPairs" << result.stereo.orderResolvedPairs;
    fs << "RightCornerOrderReversedIndices" << "[";
    for (int index : result.stereo.rightCornerOrderReversedIndices)
    {
        fs << index;
    }
    fs << "]";
    fs << "RelativeCornerOrderAdjustedIndices" << "[";
    for (int index : result.stereo.relativeCornerOrderAdjustedIndices)
    {
        fs << index;
    }
    fs << "]";
    if (result.stereo.success)
    {
        fs << "sc_R" << result.stereo.R;
        fs << "sc_T" << result.stereo.T;
        fs << "sc_E" << result.stereo.E;
        fs << "sc_F" << result.stereo.F;
        fs << "R1" << result.stereo.R1;
        fs << "P1" << result.stereo.P1;
        fs << "R2" << result.stereo.R2;
        fs << "P2" << result.stereo.P2;
        fs << "Q" << result.stereo.Q;
        fs << "ImageSize" << result.stereo.imageSize;
        fs << "StereoRMS" << result.stereo.stereoRms;
        fs << "MeanEpipolarErrorPx" << result.stereo.meanEpipolarErrorPx;
        fs << "MaxEpipolarErrorPx" << result.stereo.maxEpipolarErrorPx;
    }
    else if (result.stereo.computed)
    {
        fs << "CandidateStereoR" << result.stereo.R;
        fs << "CandidateStereoT" << result.stereo.T;
        fs << "CandidateStereoRMS" << result.stereo.stereoRms;
        fs << "CandidateMeanEpipolarErrorPx" << result.stereo.meanEpipolarErrorPx;
        fs << "CandidateMaxEpipolarErrorPx" << result.stereo.maxEpipolarErrorPx;
    }

    fs << "HandEyeComputed" << (result.handEye.computed ? 1 : 0);
    fs << "HandEyeQualityPassed" << (result.handEye.success ? 1 : 0);
    fs << "HandEyeQualityMessage" << result.handEye.qualityMessage;
    fs << "HandEyeMotionDiversityPassed" << (result.handEye.motionDiversityPassed ? 1 : 0);
    fs << "HandEyeMaxRelativeRotationDeg" << result.handEye.maxRelativeRotationDeg;
    fs << "HandEyeMaxRotationAxisSeparationDeg" << result.handEye.maxRotationAxisSeparationDeg;
    if (result.handEye.success)
    {
        fs << "R_cam2flange" << result.handEye.R_cam2flange;
        fs << "t_cam2flange" << result.handEye.t_cam2flange;
        fs << "T_cam2flange" << result.handEye.T_cam2flange;
        if (!result.handEye.T_rectifiedCam2flange.empty())
        {
            fs << "R_rectifiedCam2flange" << result.handEye.R_rectifiedCam2flange;
            fs << "t_rectifiedCam2flange" << result.handEye.t_rectifiedCam2flange;
            fs << "T_rectifiedCam2flange" << result.handEye.T_rectifiedCam2flange;
        }
        fs << "HandEyeScore" << result.handEye.score;
        fs << "HandEyeTransMean" << result.handEye.transMean;
        fs << "HandEyeTransMax" << result.handEye.transMax;
        fs << "HandEyeRotMeanDeg" << result.handEye.rotMeanDeg;
        fs << "HandEyeRotMaxDeg" << result.handEye.rotMaxDeg;
        fs << "HandEyeUsedStereoRectification" << (result.handEye.usedStereoRectification ? 1 : 0);
    }
    else if (result.handEye.computed)
    {
        fs << "CandidateR_cam2flange" << result.handEye.R_cam2flange;
        fs << "CandidateT_cam2flange" << result.handEye.t_cam2flange;
        if (!result.handEye.T_rectifiedCam2flange.empty())
        {
            fs << "CandidateT_rectifiedCam2flange" << result.handEye.T_rectifiedCam2flange;
        }
        fs << "CandidateHandEyeTransMean" << result.handEye.transMean;
        fs << "CandidateHandEyeTransMax" << result.handEye.transMax;
        fs << "CandidateHandEyeRotMeanDeg" << result.handEye.rotMeanDeg;
        fs << "CandidateHandEyeRotMaxDeg" << result.handEye.rotMaxDeg;
    }
    fs << "RetakeFrameIndices" << "[";
    for (int index : result.retakeFrameIndices)
    {
        fs << index;
    }
    fs << "]";
    fs << "FrameDiagnostics" << "[";
    for (const FrameReport& frame : result.frames)
    {
        fs << "{";
        fs << "Index" << frame.displayIndex;
        fs << "LeftCornerOrderReversed" << (frame.leftCornerOrderReversed ? 1 : 0);
        fs << "RightCornerOrderReversed" << (frame.rightCornerOrderReversed ? 1 : 0);
        fs << "StereoEpipolarErrorPx" << frame.stereoEpipolarErrorPx;
        fs << "HandEyeTranslationConsistencyMm" << frame.handEyeTranslationConsistencyMm;
        fs << "HandEyeRotationConsistencyDeg" << frame.handEyeRotationConsistencyDeg;
        fs << "RecommendedRetake" << (frame.recommendedRetake ? 1 : 0);
        fs << "Message" << frame.message;
        fs << "}";
    }
    fs << "]";
    fs.release();
    return true;
}

bool CalibrationCore::saveTextReport(
    const std::string& filePath,
    const CalibrationOptions& options,
    const CalibrationResult& result,
    std::string& errorMessage)
{
    std::ofstream out(filePath);
    if (!out.is_open())
    {
        errorMessage = "无法写入文本报告。";
        return false;
    }

    out << "Calibration Report\n";
    out << "Board columns: " << options.boardColumns << "\n";
    out << "Board rows: " << options.boardRows << "\n";
    out << "Square width mm: " << options.squareWidth << "\n";
    out << "Square height mm: " << options.squareHeight << "\n";
    out << "Overall quality passed: " << (result.success ? "yes" : "no") << "\n";
    out << "Robot pose convention: " << poseTypeName(options.robotPoseType) << "\n";
    out << "Robot rotation formula: " << poseRotationFormula(options.robotPoseType) << "\n";
    out << "Robot pose input/unit: X Y Z A B C / mm and degree\n";
    out << "Robot pose transform meaning: selected robot pose frame -> reference frame\n";
    out << "Hand-eye camera coordinate: original left camera (not stereo-rectified)\n";
    out << "Legacy cam2flange note: when input poses are TCP/end poses, the result is camera -> TCP/end, not physical flange\n";
    out << "Quality thresholds: mono RMS <= " << options.monoRmsThresholdPx
        << " px (frame <= " << options.monoFrameRmsThresholdPx
        << " px), stereo RMS <= " << options.stereoRmsThresholdPx
        << " px, epipolar mean/frame <= " << options.epipolarErrorThresholdPx
        << "/" << options.frameEpipolarErrorThresholdPx
        << " px, hand-eye translation mean <= " << options.handEyeTranslationMeanThresholdMm
        << " mm (max <= " << options.handEyeTranslationMaxThresholdMm
        << " mm), rotation mean <= " << options.handEyeRotationMeanThresholdDeg
        << " deg (max <= " << options.handEyeRotationMaxThresholdDeg << " deg)\n\n";

    out << "Logs:\n";
    for (const std::string& line : result.logs)
    {
        out << "  " << line << "\n";
    }
    out << "\n";

    appendMatrix(out, "CameraMatrix_L", result.monoLeft.cameraMatrix);
    appendMatrix(out, "DistCoeffs_L", result.monoLeft.distCoeffs);
    out << "Left RMS: " << result.monoLeft.rms << "\n";
    out << "Left quality passed: " << (result.monoLeft.success ? "yes" : "no") << "\n";
    out << "Left valid frames: " << result.monoLeft.validFrames << "\n\n";

    appendMatrix(out, "CameraMatrix_R", result.monoRight.cameraMatrix);
    appendMatrix(out, "DistCoeffs_R", result.monoRight.distCoeffs);
    out << "Right RMS: " << result.monoRight.rms << "\n";
    out << "Right quality passed: " << (result.monoRight.success ? "yes" : "no") << "\n";
    out << "Right valid frames: " << result.monoRight.validFrames << "\n\n";

    appendMatrix(out, "Stereo R", result.stereo.R);
    appendMatrix(out, "Stereo T", result.stereo.T);
    appendMatrix(out, "Stereo E", result.stereo.E);
    appendMatrix(out, "Stereo F", result.stereo.F);
    out << "Stereo RMS: " << result.stereo.stereoRms << "\n";
    out << "Mean/max epipolar error px: " << result.stereo.meanEpipolarErrorPx
        << " / " << result.stereo.maxEpipolarErrorPx << "\n";
    out << "Stereo computed / quality passed: "
        << (result.stereo.computed ? "yes" : "no") << " / "
        << (result.stereo.success ? "yes" : "no") << "\n";
    out << "Stereo quality message: " << result.stereo.qualityMessage << "\n";
    out << "Corner order resolved pairs: " << result.stereo.orderResolvedPairs
        << " / " << result.stereo.validPairs << "\n";
    out << "Right corner order reversed frame indices:";
    for (int index : result.stereo.rightCornerOrderReversedIndices)
    {
        out << " " << index;
    }
    out << "\nRelative left/right 180-degree adjustments:";
    for (int index : result.stereo.relativeCornerOrderAdjustedIndices)
    {
        out << " " << index;
    }
    out << "\n\n";

    appendMatrix(out, "R_cam2flange", result.handEye.R_cam2flange);
    appendMatrix(out, "t_cam2flange", result.handEye.t_cam2flange);
    appendMatrix(out, "T_cam2flange", result.handEye.T_cam2flange);
    appendMatrix(out, "T_rectifiedCam2flange", result.handEye.T_rectifiedCam2flange);
    out << "Hand-eye method: " << result.handEye.methodName << "\n";
    out << "Hand-eye valid frames: " << result.handEye.validFrames << "\n";
    out << "Hand-eye computed / quality passed: "
        << (result.handEye.computed ? "yes" : "no") << " / "
        << (result.handEye.success ? "yes" : "no") << "\n";
    out << "Hand-eye quality message: " << result.handEye.qualityMessage << "\n";
    out << "Hand-eye motion diversity passed: "
        << (result.handEye.motionDiversityPassed ? "yes" : "no")
        << ", max relative rotation deg: " << result.handEye.maxRelativeRotationDeg
        << ", max axis separation deg: " << result.handEye.maxRotationAxisSeparationDeg << "\n";
    out << "Hand-eye translation mean/std/max mm: "
        << result.handEye.transMean << " / "
        << result.handEye.transStd << " / "
        << result.handEye.transMax << "\n";
    out << "Hand-eye rotation mean/std/max deg: "
        << result.handEye.rotMeanDeg << " / "
        << result.handEye.rotStdDeg << " / "
        << result.handEye.rotMaxDeg << "\n\n";

    out << "Suggested retake frame indices:";
    if (result.retakeFrameIndices.empty())
    {
        out << " none\n";
    }
    else
    {
        for (int index : result.retakeFrameIndices)
        {
            out << " " << index;
        }
        out << "\n";
    }

    out << "\nFrame details:\n";
    out << "Index,LeftFound,RightFound,LeftOrderReversed,RightOrderReversed,LeftBlur,RightBlur,LeftMean,RightMean,LeftRMS,RightRMS,PnPRMS,StereoEpipolar,HandEyeTrans,HandEyeRot,Retake,Message\n";
    for (const FrameReport& frame : result.frames)
    {
        out << frame.displayIndex << ","
            << frame.leftCornersFound << ","
            << frame.rightCornersFound << ","
            << frame.leftCornerOrderReversed << ","
            << frame.rightCornerOrderReversed << ","
            << frame.leftBlur << ","
            << frame.rightBlur << ","
            << frame.leftMean << ","
            << frame.rightMean << ","
            << frame.leftReprojectionRms << ","
            << frame.rightReprojectionRms << ","
            << frame.pnpReprojectionRms << ","
            << frame.stereoEpipolarErrorPx << ","
            << frame.handEyeTranslationConsistencyMm << ","
            << frame.handEyeRotationConsistencyDeg << ","
            << frame.recommendedRetake << ","
            << frame.message << "\n";
    }
    return true;
}
}
