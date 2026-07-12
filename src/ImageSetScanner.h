#pragma once

#include <QString>
#include <QStringList>

namespace calibapp
{
struct ScanResult
{
    QStringList leftImages;
    QStringList rightImages;
    QString poseFile;
    int poseCount = 0;
    QStringList warnings;
};

class ImageSetScanner
{
public:
    static ScanResult scan(const QString& leftFolder, const QString& rightFolder, const QString& posePath);
    static int countRobotPoseLines(const QString& poseFile);

private:
    static QStringList scanImages(const QString& folder, const QString& sidePrefix);
    static QString resolvePoseFile(const QString& posePath);
};
}
