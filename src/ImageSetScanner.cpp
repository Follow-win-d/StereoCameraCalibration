#include "ImageSetScanner.h"

#include <QDir>
#include <QFile>
#include <QFileInfo>
#include <QRegularExpression>
#include <QTextStream>

#include <algorithm>

namespace calibapp
{
namespace
{
QStringList imageFilters()
{
    return QStringList() << "*.bmp" << "*.png" << "*.jpg" << "*.jpeg" << "*.tif" << "*.tiff";
}

int lastNumber(const QString& text)
{
    QRegularExpression re("(\\d+)");
    QRegularExpressionMatchIterator matches = re.globalMatch(text);
    int value = -1;
    while (matches.hasNext())
    {
        value = matches.next().captured(1).toInt();
    }
    return value;
}

bool naturalLess(const QString& lhs, const QString& rhs)
{
    const QFileInfo li(lhs);
    const QFileInfo ri(rhs);
    const int ln = lastNumber(li.baseName());
    const int rn = lastNumber(ri.baseName());
    if (ln >= 0 && rn >= 0 && ln != rn)
    {
        return ln < rn;
    }
    if (li.fileName().size() != ri.fileName().size())
    {
        return li.fileName().size() < ri.fileName().size();
    }
    return QString::localeAwareCompare(li.fileName(), ri.fileName()) < 0;
}

bool startsWithAny(const QString& name, const QStringList& prefixes)
{
    for (const QString& prefix : prefixes)
    {
        if (name.startsWith(prefix, Qt::CaseInsensitive))
        {
            return true;
        }
    }
    return false;
}
}

ScanResult ImageSetScanner::scan(const QString& leftFolder, const QString& rightFolder, const QString& posePath)
{
    ScanResult result;
    if (!leftFolder.trimmed().isEmpty())
    {
        result.leftImages = scanImages(leftFolder, "left");
    }
    if (!rightFolder.trimmed().isEmpty())
    {
        result.rightImages = scanImages(rightFolder, "right");
    }
    result.poseFile = resolvePoseFile(posePath);
    if (!result.poseFile.isEmpty())
    {
        result.poseCount = countRobotPoseLines(result.poseFile);
    }

    if (result.leftImages.isEmpty())
    {
        result.warnings << "未找到左相机图像。";
    }
    if (!rightFolder.trimmed().isEmpty() && result.rightImages.isEmpty())
    {
        result.warnings << "未找到右相机图像。";
    }
    if (!result.poseFile.isEmpty() && result.poseCount == 0)
    {
        result.warnings << "未找到有效的机器人位姿数据行。";
    }
    return result;
}

QStringList ImageSetScanner::scanImages(const QString& folder, const QString& sidePrefix)
{
    QDir dir(folder);
    if (!dir.exists())
    {
        return {};
    }

    QFileInfoList all = dir.entryInfoList(imageFilters(), QDir::Files, QDir::Name);
    QStringList preferred;
    QStringList fallback;
    const QStringList leftPrefixes = QStringList() << "L" << "left";
    const QStringList rightPrefixes = QStringList() << "R" << "right";
    const QStringList prefixes = sidePrefix == "right" ? rightPrefixes : leftPrefixes;

    for (const QFileInfo& info : all)
    {
        const QString path = info.absoluteFilePath();
        fallback << path;
        if (startsWithAny(info.baseName(), prefixes))
        {
            preferred << path;
        }
    }

    QStringList selected = preferred.isEmpty() ? fallback : preferred;
    std::sort(selected.begin(), selected.end(), naturalLess);
    return selected;
}

QString ImageSetScanner::resolvePoseFile(const QString& posePath)
{
    const QString trimmed = posePath.trimmed();
    if (trimmed.isEmpty())
    {
        return {};
    }

    QFileInfo info(trimmed);
    if (info.isFile())
    {
        return info.absoluteFilePath();
    }
    if (!info.isDir())
    {
        return {};
    }

    QDir dir(info.absoluteFilePath());
    QFileInfoList files = dir.entryInfoList(QStringList() << "*.txt" << "*.csv", QDir::Files, QDir::Name);
    if (files.isEmpty())
    {
        return {};
    }

    for (const QFileInfo& file : files)
    {
        if (file.baseName().contains("robot", Qt::CaseInsensitive) ||
            file.baseName().contains("pose", Qt::CaseInsensitive))
        {
            return file.absoluteFilePath();
        }
    }
    return files.first().absoluteFilePath();
}

int ImageSetScanner::countRobotPoseLines(const QString& poseFile)
{
    QFile file(poseFile);
    if (!file.open(QIODevice::ReadOnly | QIODevice::Text))
    {
        return 0;
    }

    int count = 0;
    QTextStream stream(&file);
    while (!stream.atEnd())
    {
        QString line = stream.readLine();
        line.replace(",", " ");
        line.replace(";", " ");
        const QStringList parts = line.split(QRegularExpression("\\s+"), QString::SkipEmptyParts);
        int numericCount = 0;
        for (const QString& part : parts)
        {
            bool ok = false;
            part.toDouble(&ok);
            if (ok)
            {
                ++numericCount;
            }
        }
        if (numericCount >= 6)
        {
            ++count;
        }
    }
    return count;
}
}
