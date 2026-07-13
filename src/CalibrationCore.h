#pragma once

#include <opencv2/opencv.hpp>

#include <string>
#include <vector>

namespace calibapp
{
enum class PoseType
{
    RokaeAbcXyz,
    KukaAbcZyx
};

struct CalibrationOptions
{
    int boardColumns = 8;
    int boardRows = 11;
    double squareWidth = 3.0;
    double squareHeight = 3.0;
    cv::Size searchWindow = cv::Size(15, 15);
    PoseType robotPoseType = PoseType::RokaeAbcXyz;
    double monoRmsThresholdPx = 1.0;
    double monoFrameRmsThresholdPx = 1.5;
    double stereoRmsThresholdPx = 1.0;
    double epipolarErrorThresholdPx = 1.0;
    double frameEpipolarErrorThresholdPx = 1.5;
    double handEyeTranslationMeanThresholdMm = 2.0;
    double handEyeTranslationMaxThresholdMm = 5.0;
    double handEyeRotationMeanThresholdDeg = 0.6;
    double handEyeRotationMaxThresholdDeg = 1.5;
};

struct FrameInput
{
    int displayIndex = 0;
    std::string leftPath;
    std::string rightPath;
};

struct RobotPose
{
    cv::Mat R_gripper2base;
    cv::Mat t_gripper2base;
};

struct FrameReport
{
    int displayIndex = 0;
    std::string leftPath;
    std::string rightPath;
    bool leftLoaded = false;
    bool rightLoaded = false;
    bool leftCornersFound = false;
    bool rightCornersFound = false;
    double leftBlur = 0.0;
    double rightBlur = 0.0;
    double leftMean = 0.0;
    double rightMean = 0.0;
    double leftReprojectionRms = -1.0;
    double rightReprojectionRms = -1.0;
    double pnpReprojectionRms = -1.0;
    double stereoEpipolarErrorPx = -1.0;
    double handEyeTranslationConsistencyMm = -1.0;
    double handEyeRotationConsistencyDeg = -1.0;
    bool leftCornerOrderReversed = false;
    bool rightCornerOrderReversed = false;
    bool leftCornerOrderResolved = false;
    bool rightCornerOrderResolved = false;
    bool recommendedRetake = false;
    std::string message;
    cv::Mat leftPreview;
    cv::Mat rightPreview;
};

struct MonoResult
{
    bool success = false;
    std::string cameraName;
    cv::Mat cameraMatrix;
    cv::Mat distCoeffs;
    std::vector<cv::Mat> rvecs;
    std::vector<cv::Mat> tvecs;
    std::vector<double> frameRms;
    double rms = -1.0;
    double meanFrameRms = -1.0;
    double maxFrameRms = -1.0;
    int validFrames = 0;
};

struct StereoResult
{
    bool computed = false;
    bool success = false;
    MonoResult left;
    MonoResult right;
    cv::Mat R;
    cv::Mat T;
    cv::Mat E;
    cv::Mat F;
    cv::Mat R1;
    cv::Mat R2;
    cv::Mat P1;
    cv::Mat P2;
    cv::Mat Q;
    cv::Size imageSize;
    double stereoRms = -1.0;
    double meanEpipolarErrorPx = -1.0;
    double maxEpipolarErrorPx = -1.0;
    int validPairs = 0;
    int orderResolvedPairs = 0;
    std::vector<int> rightCornerOrderReversedIndices;
    std::vector<int> relativeCornerOrderAdjustedIndices;
    std::string qualityMessage;
};

struct HandEyeResult
{
    bool computed = false;
    bool success = false;
    std::string methodName;
    cv::Mat R_cam2flange;
    cv::Mat t_cam2flange;
    cv::Mat T_cam2flange;
    cv::Mat R_rectifiedCam2flange;
    cv::Mat t_rectifiedCam2flange;
    cv::Mat T_rectifiedCam2flange;
    double score = -1.0;
    double transMean = -1.0;
    double transStd = -1.0;
    double transMax = -1.0;
    double rotMeanDeg = -1.0;
    double rotStdDeg = -1.0;
    double rotMaxDeg = -1.0;
    int validFrames = 0;
    bool usedStereoRectification = false;
    bool motionDiversityPassed = false;
    double maxRelativeRotationDeg = -1.0;
    double maxRotationAxisSeparationDeg = -1.0;
    std::string qualityMessage;
};

struct CalibrationResult
{
    bool success = false;
    std::vector<std::string> logs;
    std::vector<FrameReport> frames;
    MonoResult monoLeft;
    MonoResult monoRight;
    StereoResult stereo;
    HandEyeResult handEye;
    std::vector<int> retakeFrameIndices;
};

class CalibrationCore
{
public:
    static CalibrationResult detectCorners(
        const CalibrationOptions& options,
        const std::vector<FrameInput>& frames);

    static CalibrationResult run(
        const CalibrationOptions& options,
        const std::vector<FrameInput>& frames,
        const std::vector<RobotPose>& robotPoses);

    static bool readRobotPoses(
        const std::string& filePath,
        PoseType type,
        std::vector<RobotPose>& poses,
        std::string& errorMessage);

    static bool saveOpenCvYaml(
        const std::string& filePath,
        const CalibrationOptions& options,
        const CalibrationResult& result,
        std::string& errorMessage);

    static bool saveTextReport(
        const std::string& filePath,
        const CalibrationOptions& options,
        const CalibrationResult& result,
        std::string& errorMessage);
};
}
