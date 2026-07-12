#include "CvQtBridge.h"

namespace calibapp
{
QImage CvQtBridge::matToQImage(const cv::Mat& mat)
{
    if (mat.empty())
    {
        return {};
    }

    if (mat.type() == CV_8UC1)
    {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_Grayscale8);
        return image.copy();
    }
    if (mat.type() == CV_8UC3)
    {
        cv::Mat rgb;
        cv::cvtColor(mat, rgb, cv::COLOR_BGR2RGB);
        QImage image(rgb.data, rgb.cols, rgb.rows, static_cast<int>(rgb.step), QImage::Format_RGB888);
        return image.copy();
    }
    if (mat.type() == CV_8UC4)
    {
        QImage image(mat.data, mat.cols, mat.rows, static_cast<int>(mat.step), QImage::Format_ARGB32);
        return image.copy();
    }

    cv::Mat converted;
    mat.convertTo(converted, CV_8U);
    return matToQImage(converted);
}

QPixmap CvQtBridge::matToPixmap(const cv::Mat& mat, const QSize& targetSize)
{
    QImage image = matToQImage(mat);
    if (image.isNull())
    {
        return {};
    }
    return QPixmap::fromImage(image).scaled(targetSize, Qt::KeepAspectRatio, Qt::SmoothTransformation);
}
}
