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

bool findChessboardCornersRobust(
    const cv::Mat& image,
    cv::Size boardSize,
    cv::Size searchWindow,
    std::vector<cv::Point2f>& corners)
{
    corners.clear();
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

#if CV_VERSION_MAJOR >= 4
    if (cv::findChessboardCornersSB(gray, boardSize, corners, cv::CALIB_CB_NORMALIZE_IMAGE))
    {
        return true;
    }
#endif

    const int flags = cv::CALIB_CB_ADAPTIVE_THRESH | cv::CALIB_CB_NORMALIZE_IMAGE | cv::CALIB_CB_FILTER_QUADS;
    if (!cv::findChessboardCorners(gray, boardSize, corners, flags))
    {
        return false;
    }

    cv::cornerSubPix(
        gray,
        corners,
        searchWindow,
        cv::Size(-1, -1),
        cv::TermCriteria(cv::TermCriteria::COUNT + cv::TermCriteria::EPS, 60, 1e-4));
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
    const cv::Mat& fundamental)
{
    if (leftPoints.empty() || leftPoints.size() != rightPoints.size() || fundamental.empty())
    {
        return std::numeric_limits<double>::infinity();
    }

    double totalErr = 0.0;
    size_t totalCount = 0;
    for (size_t i = 0; i < leftPoints.size(); ++i)
    {
        std::vector<cv::Vec3f> linesInRight;
        std::vector<cv::Vec3f> linesInLeft;
        cv::computeCorrespondEpilines(leftPoints[i], 1, fundamental, linesInRight);
        cv::computeCorrespondEpilines(rightPoints[i], 2, fundamental, linesInLeft);

        for (size_t j = 0; j < leftPoints[i].size(); ++j)
        {
            const cv::Vec3f lr = linesInRight[j];
            const cv::Vec3f ll = linesInLeft[j];
            const double errR = std::fabs(lr[0] * rightPoints[i][j].x + lr[1] * rightPoints[i][j].y + lr[2]) /
                std::sqrt(lr[0] * lr[0] + lr[1] * lr[1]);
            const double errL = std::fabs(ll[0] * leftPoints[i][j].x + ll[1] * leftPoints[i][j].y + ll[2]) /
                std::sqrt(ll[0] * ll[0] + ll[1] * ll[1]);
            totalErr += 0.5 * (errL + errR);
            ++totalCount;
        }
    }

    return totalCount > 0 ? totalErr / static_cast<double>(totalCount) : std::numeric_limits<double>::infinity();
}

cv::Mat angleToRotationMatrix(double a, double b, double c, PoseType type)
{
    const double angA = a * CV_PI / 180.0;
    const double angB = b * CV_PI / 180.0;
    const double angC = c * CV_PI / 180.0;

    if (type == PoseType::EulerZyz)
    {
        cv::Mat Rz1 = (cv::Mat_<double>(3, 3) <<
            std::cos(angA), -std::sin(angA), 0,
            std::sin(angA), std::cos(angA), 0,
            0, 0, 1);
        cv::Mat Ry = (cv::Mat_<double>(3, 3) <<
            std::cos(angB), 0, std::sin(angB),
            0, 1, 0,
            -std::sin(angB), 0, std::cos(angB));
        cv::Mat Rz2 = (cv::Mat_<double>(3, 3) <<
            std::cos(angC), -std::sin(angC), 0,
            std::sin(angC), std::cos(angC), 0,
            0, 0, 1);
        return Rz1 * Ry * Rz2;
    }

    cv::Mat Rz = (cv::Mat_<double>(3, 3) <<
        std::cos(angA), -std::sin(angA), 0,
        std::sin(angA), std::cos(angA), 0,
        0, 0, 1);
    cv::Mat Ry = (cv::Mat_<double>(3, 3) <<
        std::cos(angB), 0, std::sin(angB),
        0, 1, 0,
        -std::sin(angB), 0, std::cos(angB));
    cv::Mat Rx = (cv::Mat_<double>(3, 3) <<
        1, 0, 0,
        0, std::cos(angC), -std::sin(angC),
        0, std::sin(angC), std::cos(angC));
    return Rz * Ry * Rx;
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
    cv::Size imageSize)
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
    result.success = !result.cameraMatrix.empty() && !result.distCoeffs.empty();
    return result;
}

void markHighReprojectionFrames(
    CalibrationResult& result,
    const std::vector<int>& sourceFrameIndices,
    const std::vector<double>& frameRms,
    const std::vector<FrameInput>& frames,
    bool leftCamera)
{
    if (frameRms.empty())
    {
        return;
    }
    const ErrorStats stats = calcStats(frameRms);
    const double threshold = std::max(1.0, stats.mean + 2.0 * stats.stddev);
    for (size_t i = 0; i < frameRms.size() && i < sourceFrameIndices.size(); ++i)
    {
        if (frameRms[i] > threshold)
        {
            const int inputIndex = sourceFrameIndices[i];
            mergeRetakeIndex(result, frames[inputIndex].displayIndex);
            for (FrameReport& report : result.frames)
            {
                if (report.displayIndex == frames[inputIndex].displayIndex)
                {
                    if (leftCamera)
                    {
                        report.leftReprojectionRms = frameRms[i];
                    }
                    else
                    {
                        report.rightReprojectionRms = frameRms[i];
                    }
                    report.recommendedRetake = true;
                    report.message = "重投影 RMS 过高，建议重拍。";
                    break;
                }
            }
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
        const bool leftFound = findChessboardCornersRobust(left, boardSize, options.searchWindow, leftCorners);
        const bool rightFound = findChessboardCornersRobust(right, boardSize, options.searchWindow, rightCorners);
        if (!leftFound || !rightFound)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        objectPoints.push_back(singleObjectPoints);
        leftPoints.push_back(leftCorners);
        rightPoints.push_back(rightCorners);
        sourceIndices.push_back(static_cast<int>(i));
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
    result.left.success = true;
    result.right.meanFrameRms = rightStats.mean;
    result.right.maxFrameRms = rightStats.maxValue;
    result.right.validFrames = result.validPairs;
    result.right.success = true;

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

    result.meanEpipolarErrorPx = computeMeanEpipolarErrorPx(leftPoints, rightPoints, result.F);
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

    result.success = true;
    markHighReprojectionFrames(aggregate, sourceIndices, result.left.frameRms, frames, true);
    markHighReprojectionFrames(aggregate, sourceIndices, result.right.frameRms, frames, false);
    return result;
}

HandEyeResult calibrateHandEye(
    CalibrationResult& aggregate,
    const CalibrationOptions& options,
    const std::vector<FrameInput>& frames,
    const std::vector<RobotPose>& robotPoses,
    const MonoResult& monoLeft,
    const StereoResult& stereo)
{
    HandEyeResult result;
    if (!monoLeft.success || robotPoses.size() < 3)
    {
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

    cv::Mat map1;
    cv::Mat map2;
    cv::Mat K_forPnP;
    cv::Mat distForPnP = cv::Mat::zeros(4, 1, CV_64F);
    const bool canUseStereoRectification =
        options.useStereoRectificationForHandEye &&
        stereo.success &&
        !stereo.R1.empty() &&
        !stereo.P1.empty();

    if (canUseStereoRectification)
    {
        cv::initUndistortRectifyMap(
            monoLeft.cameraMatrix,
            monoLeft.distCoeffs,
            stereo.R1,
            stereo.P1,
            imageSize,
            CV_16SC2,
            map1,
            map2);
        K_forPnP = stereo.P1(cv::Rect(0, 0, 3, 3)).clone();
        result.usedStereoRectification = true;
    }
    else
    {
        K_forPnP = cv::getOptimalNewCameraMatrix(monoLeft.cameraMatrix, monoLeft.distCoeffs, imageSize, 1, imageSize, 0);
        cv::initUndistortRectifyMap(
            monoLeft.cameraMatrix,
            monoLeft.distCoeffs,
            cv::Mat(),
            K_forPnP,
            imageSize,
            CV_16SC2,
            map1,
            map2);
        result.usedStereoRectification = false;
    }

    const cv::Size boardSize = boardSizeFromOptions(options);
    const std::vector<cv::Point3f> objectPoints =
        buildChessboardObjectPoints(boardSize, options.squareWidth, options.squareHeight);

    std::vector<cv::Mat> R_target2cam;
    std::vector<cv::Mat> t_target2cam;
    std::vector<cv::Mat> R_gripper_valid;
    std::vector<cv::Mat> t_gripper_valid;
    std::vector<int> sourceFrameIndices;
    const int nFrames = std::min(static_cast<int>(frames.size()), static_cast<int>(robotPoses.size()));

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

        cv::Mat rectified;
        cv::remap(image, rectified, map1, map2, cv::INTER_LINEAR);
        std::vector<cv::Point2f> corners;
        if (!findChessboardCornersRobust(rectified, boardSize, options.searchWindow, corners))
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        cv::Mat rvec;
        cv::Mat tvec;
        const bool pnpOk = cv::solvePnP(objectPoints, corners, K_forPnP, distForPnP, rvec, tvec, false, cv::SOLVEPNP_ITERATIVE);
        if (!pnpOk)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }
        const double pnpRms = computeReprojectionRms(objectPoints, corners, rvec, tvec, K_forPnP, distForPnP);
        if (!std::isfinite(pnpRms) || pnpRms > 1.5)
        {
            mergeRetakeIndex(aggregate, frames[i].displayIndex);
            continue;
        }

        cv::Mat Rmat;
        cv::Rodrigues(rvec, Rmat);
        R_target2cam.push_back(Rmat);
        t_target2cam.push_back(tvec);
        R_gripper_valid.push_back(robotPoses[i].R_gripper2base);
        t_gripper_valid.push_back(robotPoses[i].t_gripper2base);
        sourceFrameIndices.push_back(i);

        for (FrameReport& report : aggregate.frames)
        {
            if (report.displayIndex == frames[i].displayIndex)
            {
                report.pnpReprojectionRms = pnpRms;
                break;
            }
        }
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
        }
    }

    if (!result.R_cam2flange.empty() && !result.t_cam2flange.empty())
    {
        result.T_cam2flange = makeHomogeneous(result.R_cam2flange, result.t_cam2flange);
        result.success = true;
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
            report.leftCornersFound = findChessboardCornersRobust(left, boardSize, options.searchWindow, corners);
            report.leftPreview = drawCornerPreview(left, boardSize, corners, report.leftCornersFound);
        }
        if (!frame.rightPath.empty())
        {
            right = cv::imread(frame.rightPath, cv::IMREAD_COLOR);
            report.rightLoaded = !right.empty();
            report.rightBlur = laplacianVariance(right);
            report.rightMean = meanIntensity(right);
            std::vector<cv::Point2f> corners;
            report.rightCornersFound = findChessboardCornersRobust(right, boardSize, options.searchWindow, corners);
            report.rightPreview = drawCornerPreview(right, boardSize, corners, report.rightCornersFound);
        }

        const bool leftBad = !frame.leftPath.empty() &&
            (!report.leftLoaded || !report.leftCornersFound || isQualitySuspicious(report.leftBlur, report.leftMean));
        const bool rightBad = !frame.rightPath.empty() &&
            (!report.rightLoaded || !report.rightCornersFound || isQualitySuspicious(report.rightBlur, report.rightMean));

        report.recommendedRetake = leftBad || rightBad;
        if (report.recommendedRetake)
        {
            mergeRetakeIndex(result, report.displayIndex);
        }
        report.message = report.recommendedRetake ? "请检查或重新拍摄此帧。" : "正常";
        result.frames.push_back(report);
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
        if (result.stereo.success)
        {
            result.monoLeft = result.stereo.left;
            result.monoRight = result.stereo.right;
            addLog(result, "双目标定完成。");
        }
        else
        {
            addLog(result, "双目标定已跳过或失败：有效图像对少于 8 对。");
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
        result.monoLeft = calibrateMonoFromPoints("Left", objectPoints, imagePoints, imageSize);
        markHighReprojectionFrames(result, sourceFrameIndices, result.monoLeft.frameRms, frames, true);
        if (result.monoLeft.success)
        {
            addLog(result, "左相机单目标定完成。");
        }
        else
        {
            addLog(result, "左相机单目标定失败：有效帧少于 5 帧。");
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
        result.monoRight = calibrateMonoFromPoints("Right", objectPoints, imagePoints, imageSize);
        markHighReprojectionFrames(result, sourceFrameIndices, result.monoRight.frameRms, frames, false);
        if (result.monoRight.success)
        {
            addLog(result, "右相机单目标定完成。");
        }
    }

    if (!robotPoses.empty())
    {
        addLog(result, "检测到机器人位姿，正在执行眼在手上手眼标定。");
        result.handEye = calibrateHandEye(result, options, frames, robotPoses, result.monoLeft, result.stereo);
        if (result.handEye.success)
        {
            addLog(result, "手眼标定完成。");
        }
        else
        {
            addLog(result, "手眼标定失败或已跳过。");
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

    result.success = result.monoLeft.success || result.stereo.success || result.handEye.success;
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
        pose.R_gripper2base = angleToRotationMatrix(c, b, a, type);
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
    const CalibrationResult& result,
    std::string& errorMessage)
{
    cv::FileStorage fs(filePath, cv::FileStorage::WRITE | cv::FileStorage::FORMAT_YAML);
    if (!fs.isOpened())
    {
        errorMessage = "无法写入 YAML 文件。";
        return false;
    }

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
    }
    if (result.handEye.success)
    {
        fs << "R_cam2flange" << result.handEye.R_cam2flange;
        fs << "t_cam2flange" << result.handEye.t_cam2flange;
        fs << "T_cam2flange" << result.handEye.T_cam2flange;
        fs << "HandEyeScore" << result.handEye.score;
        fs << "HandEyeTransMean" << result.handEye.transMean;
        fs << "HandEyeRotMeanDeg" << result.handEye.rotMeanDeg;
        fs << "HandEyeUsedStereoRectification" << (result.handEye.usedStereoRectification ? 1 : 0);
    }
    fs << "RetakeFrameIndices" << "[";
    for (int index : result.retakeFrameIndices)
    {
        fs << index;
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
    out << "Use stereo rectification for hand-eye: " << (options.useStereoRectificationForHandEye ? "yes" : "no") << "\n\n";

    out << "Logs:\n";
    for (const std::string& line : result.logs)
    {
        out << "  " << line << "\n";
    }
    out << "\n";

    appendMatrix(out, "CameraMatrix_L", result.monoLeft.cameraMatrix);
    appendMatrix(out, "DistCoeffs_L", result.monoLeft.distCoeffs);
    out << "Left RMS: " << result.monoLeft.rms << "\n";
    out << "Left valid frames: " << result.monoLeft.validFrames << "\n\n";

    appendMatrix(out, "CameraMatrix_R", result.monoRight.cameraMatrix);
    appendMatrix(out, "DistCoeffs_R", result.monoRight.distCoeffs);
    out << "Right RMS: " << result.monoRight.rms << "\n";
    out << "Right valid frames: " << result.monoRight.validFrames << "\n\n";

    appendMatrix(out, "Stereo R", result.stereo.R);
    appendMatrix(out, "Stereo T", result.stereo.T);
    appendMatrix(out, "Stereo E", result.stereo.E);
    appendMatrix(out, "Stereo F", result.stereo.F);
    out << "Stereo RMS: " << result.stereo.stereoRms << "\n";
    out << "Mean epipolar error px: " << result.stereo.meanEpipolarErrorPx << "\n\n";

    appendMatrix(out, "R_cam2flange", result.handEye.R_cam2flange);
    appendMatrix(out, "t_cam2flange", result.handEye.t_cam2flange);
    appendMatrix(out, "T_cam2flange", result.handEye.T_cam2flange);
    out << "Hand-eye method: " << result.handEye.methodName << "\n";
    out << "Hand-eye valid frames: " << result.handEye.validFrames << "\n";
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
    out << "Index,LeftFound,RightFound,LeftBlur,RightBlur,LeftMean,RightMean,LeftRMS,RightRMS,PnPRMS,Retake,Message\n";
    for (const FrameReport& frame : result.frames)
    {
        out << frame.displayIndex << ","
            << frame.leftCornersFound << ","
            << frame.rightCornersFound << ","
            << frame.leftBlur << ","
            << frame.rightBlur << ","
            << frame.leftMean << ","
            << frame.rightMean << ","
            << frame.leftReprojectionRms << ","
            << frame.rightReprojectionRms << ","
            << frame.pnpReprojectionRms << ","
            << frame.recommendedRetake << ","
            << frame.message << "\n";
    }
    return true;
}
}
