#pragma once

#include <QPixmap>
#include <opencv2/opencv.hpp>

namespace calibapp
{
class CvQtBridge
{
public:
    static QImage matToQImage(const cv::Mat& mat);
    static QPixmap matToPixmap(const cv::Mat& mat, const QSize& targetSize);
};
}
