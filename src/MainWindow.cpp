#include "MainWindow.h"

#include "CvQtBridge.h"

#include <QApplication>
#include <QFileDialog>
#include <QFormLayout>
#include <QGridLayout>
#include <QGroupBox>
#include <QHeaderView>
#include <QMessageBox>
#include <QSplitter>
#include <QVBoxLayout>

#include <sstream>

namespace calibapp
{
namespace
{
QPushButton* makeBrowseButton()
{
    QPushButton* button = new QPushButton("...");
    button->setFixedWidth(36);
    return button;
}

const char* yesNoUtf8(bool value)
{
    return value ? "是" : "否";
}

QString yesNo(bool value)
{
    return QString::fromUtf8(yesNoUtf8(value));
}

void appendMat(std::ostringstream& out, const std::string& title, const cv::Mat& mat)
{
    out << title << ":\n";
    if (mat.empty())
    {
        out << "（空）\n";
    }
    else
    {
        out << mat << "\n";
    }
}
}

MainWindow::MainWindow(QWidget* parent)
    : QMainWindow(parent)
{
    setWindowTitle("双目相机内外参与手眼标定工具");
    resize(1320, 820);

    QWidget* central = new QWidget(this);
    setCentralWidget(central);

    leftFolderEdit_ = new QLineEdit;
    rightFolderEdit_ = new QLineEdit;
    posePathEdit_ = new QLineEdit;
    posePathEdit_->setToolTip(
        "位姿必须表示同一个刚性末端坐标系相对固定参考系。\n"
        "若导出的是 TCP/end 位姿，手眼结果就是相机到 TCP/end；"
        "只有导出法兰位姿时才表示相机到物理法兰。");
    outputFolderEdit_ = new QLineEdit;

    QPushButton* leftBrowse = makeBrowseButton();
    QPushButton* rightBrowse = makeBrowseButton();
    QPushButton* poseBrowse = makeBrowseButton();
    QPushButton* outputBrowse = makeBrowseButton();

    rowsSpin_ = new QSpinBox;
    rowsSpin_->setRange(2, 50);
    rowsSpin_->setValue(11);
    colsSpin_ = new QSpinBox;
    colsSpin_->setRange(2, 50);
    colsSpin_->setValue(8);
    squareSpin_ = new QDoubleSpinBox;
    squareSpin_->setRange(0.01, 1000.0);
    squareSpin_->setDecimals(3);
    squareSpin_->setValue(3.0);
    squareSpin_->setSuffix(" mm");

    robotPoseTypeCombo_ = new QComboBox;
    robotPoseTypeCombo_->addItem(
        "珞石：A/B/C 分别绕 X/Y/Z",
        static_cast<int>(PoseType::RokaeAbcXyz));
    robotPoseTypeCombo_->addItem(
        "KUKA：A/B/C 分别绕 Z/Y/X",
        static_cast<int>(PoseType::KukaAbcZyx));
    robotPoseTypeCombo_->setCurrentIndex(0);
    robotPoseTypeCombo_->setToolTip(
        "位姿行为 X Y Z A B C，角度单位为度。\n"
        "珞石：Rz(C) * Ry(B) * Rx(A)；KUKA：Rz(A) * Ry(B) * Rx(C)。");
    saveYamlCheck_ = new QCheckBox("保存 OpenCV YAML 文件");
    saveYamlCheck_->setChecked(true);
    saveTxtCheck_ = new QCheckBox("保存 TXT 报告");
    saveTxtCheck_->setChecked(true);

    QGroupBox* inputBox = new QGroupBox("输入");
    QGridLayout* inputLayout = new QGridLayout(inputBox);
    inputLayout->addWidget(new QLabel("左相机图像文件夹"), 0, 0);
    inputLayout->addWidget(leftFolderEdit_, 0, 1);
    inputLayout->addWidget(leftBrowse, 0, 2);
    inputLayout->addWidget(new QLabel("右相机图像文件夹"), 1, 0);
    inputLayout->addWidget(rightFolderEdit_, 1, 1);
    inputLayout->addWidget(rightBrowse, 1, 2);
    inputLayout->addWidget(new QLabel("机器人末端位姿文件或文件夹"), 2, 0);
    inputLayout->addWidget(posePathEdit_, 2, 1);
    inputLayout->addWidget(poseBrowse, 2, 2);
    inputLayout->addWidget(new QLabel("输出文件夹"), 3, 0);
    inputLayout->addWidget(outputFolderEdit_, 3, 1);
    inputLayout->addWidget(outputBrowse, 3, 2);

    QGroupBox* paramBox = new QGroupBox("标定板与输出设置");
    QGridLayout* paramLayout = new QGridLayout(paramBox);
    paramLayout->addWidget(new QLabel("内角点行数"), 0, 0);
    paramLayout->addWidget(rowsSpin_, 0, 1);
    paramLayout->addWidget(new QLabel("内角点列数"), 0, 2);
    paramLayout->addWidget(colsSpin_, 0, 3);
    paramLayout->addWidget(new QLabel("方格边长"), 0, 4);
    paramLayout->addWidget(squareSpin_, 0, 5);
    paramLayout->addWidget(new QLabel("机器人 ABC 角定义"), 1, 0);
    paramLayout->addWidget(robotPoseTypeCombo_, 1, 1, 1, 2);
    paramLayout->addWidget(saveYamlCheck_, 1, 3);
    paramLayout->addWidget(saveTxtCheck_, 1, 4);

    QPushButton* scanButton = new QPushButton("扫描输入");
    QPushButton* detectButton = new QPushButton("检测角点");
    QPushButton* calibrateButton = new QPushButton("开始标定");
    summaryLabel_ = new QLabel("尚未扫描输入。");
    summaryLabel_->setMinimumHeight(28);

    QHBoxLayout* actionLayout = new QHBoxLayout;
    actionLayout->addWidget(scanButton);
    actionLayout->addWidget(detectButton);
    actionLayout->addWidget(calibrateButton);
    actionLayout->addStretch(1);

    frameTable_ = new QTableWidget;
    frameTable_->setColumnCount(14);
    frameTable_->setHorizontalHeaderLabels(QStringList()
        << "序号" << "左图角点" << "右图角点" << "左序180°" << "右序180°"
        << "左图清晰度" << "右图清晰度" << "左图平均灰度" << "右图平均灰度"
        << "极线误差(px)" << "手眼平移(mm)" << "手眼旋转(°)" << "建议重拍" << "说明");
    frameTable_->horizontalHeader()->setSectionResizeMode(QHeaderView::Interactive);
    frameTable_->horizontalHeader()->setStretchLastSection(true);
    frameTable_->setSelectionBehavior(QAbstractItemView::SelectRows);
    frameTable_->setSelectionMode(QAbstractItemView::SingleSelection);

    leftPreviewLabel_ = new QLabel("左图预览");
    rightPreviewLabel_ = new QLabel("右图预览");
    leftPreviewLabel_->setAlignment(Qt::AlignCenter);
    rightPreviewLabel_->setAlignment(Qt::AlignCenter);
    leftPreviewLabel_->setMinimumSize(0, 0);
    rightPreviewLabel_->setMinimumSize(0, 0);
    leftPreviewLabel_->setFrameShape(QFrame::StyledPanel);
    rightPreviewLabel_->setFrameShape(QFrame::StyledPanel);

    QSplitter* previewSplitter = new QSplitter(Qt::Horizontal);
    previewSplitter->addWidget(leftPreviewLabel_);
    previewSplitter->addWidget(rightPreviewLabel_);

    resultText_ = new QPlainTextEdit;
    resultText_->setReadOnly(true);
    logText_ = new QPlainTextEdit;
    logText_->setReadOnly(true);

    QSplitter* bottomSplitter = new QSplitter(Qt::Horizontal);
    bottomSplitter->addWidget(resultText_);
    bottomSplitter->addWidget(logText_);
    bottomSplitter->setStretchFactor(0, 3);
    bottomSplitter->setStretchFactor(1, 2);

    QSplitter* contentSplitter = new QSplitter(Qt::Vertical);
    contentSplitter->addWidget(frameTable_);
    contentSplitter->addWidget(previewSplitter);
    contentSplitter->addWidget(bottomSplitter);
    contentSplitter->setStretchFactor(0, 1);
    contentSplitter->setStretchFactor(1, 2);
    contentSplitter->setStretchFactor(2, 1);
    contentSplitter->setChildrenCollapsible(true);
    contentSplitter->setCollapsible(0, false);
    contentSplitter->setCollapsible(1, true);
    contentSplitter->setCollapsible(2, true);

    QVBoxLayout* mainLayout = new QVBoxLayout(central);
    mainLayout->addWidget(inputBox);
    mainLayout->addWidget(paramBox);
    mainLayout->addLayout(actionLayout);
    mainLayout->addWidget(summaryLabel_);
    mainLayout->addWidget(contentSplitter, 1);

    connect(leftBrowse, &QPushButton::clicked, this, [this]() { browseFolder(leftFolderEdit_); });
    connect(rightBrowse, &QPushButton::clicked, this, [this]() { browseFolder(rightFolderEdit_); });
    connect(outputBrowse, &QPushButton::clicked, this, [this]() { browseFolder(outputFolderEdit_); });
    connect(poseBrowse, &QPushButton::clicked, this, [this]() { browsePosePath(); });
    connect(scanButton, &QPushButton::clicked, this, [this]() { refreshScanSummary(); });
    connect(detectButton, &QPushButton::clicked, this, [this]() { runCornerDetection(); });
    connect(calibrateButton, &QPushButton::clicked, this, [this]() { runCalibration(); });
    connect(frameTable_, &QTableWidget::cellClicked, this, [this](int row, int) { showFramePreview(row); });
}

UiRequest MainWindow::makeRequest() const
{
    UiRequest request;
    request.leftFolder = leftFolderEdit_->text();
    request.rightFolder = rightFolderEdit_->text();
    request.posePath = posePathEdit_->text();
    request.outputFolder = outputFolderEdit_->text();
    request.boardRows = rowsSpin_->value();
    request.boardColumns = colsSpin_->value();
    request.squareSizeMm = squareSpin_->value();
    request.robotPoseType = static_cast<PoseType>(robotPoseTypeCombo_->currentData().toInt());
    request.saveYaml = saveYamlCheck_->isChecked();
    request.saveText = saveTxtCheck_->isChecked();
    return request;
}

void MainWindow::browseFolder(QLineEdit* target)
{
    const QString folder = QFileDialog::getExistingDirectory(this, "选择文件夹", target->text());
    if (!folder.isEmpty())
    {
        target->setText(folder);
        refreshScanSummary();
    }
}

void MainWindow::browsePosePath()
{
    const QString file = QFileDialog::getOpenFileName(
        this,
        "选择机器人位姿文件",
        posePathEdit_->text(),
        "文本文件 (*.txt *.csv);;所有文件 (*.*)");
    if (!file.isEmpty())
    {
        posePathEdit_->setText(file);
        refreshScanSummary();
    }
}

void MainWindow::refreshScanSummary()
{
    const ScanResult scan = service_.scanInputs(makeRequest());
    QString summary = QString("左图数量：%1 | 右图数量：%2 | 位姿文件：%3 | 位姿数量：%4 | 姿态定义：%5")
        .arg(scan.leftImages.size())
        .arg(scan.rightImages.size())
        .arg(scan.poseFile.isEmpty() ? "无" : scan.poseFile)
        .arg(scan.poseCount)
        .arg(robotPoseTypeCombo_->currentText());
    if (!scan.warnings.isEmpty())
    {
        summary += " | 警告：" + scan.warnings.join("；");
    }
    summaryLabel_->setText(summary);
    appendLog(summary);
}

void MainWindow::runCornerDetection()
{
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QString error;
    lastResult_ = service_.detectCorners(makeRequest(), error);
    QApplication::restoreOverrideCursor();
    if (!error.isEmpty())
    {
        QMessageBox::warning(this, "角点检测", error);
        return;
    }
    populateTable(lastResult_);
    setResultText(lastResult_);
    for (const std::string& line : lastResult_.logs)
    {
        appendLog(QString::fromUtf8(line.c_str()));
    }
    if (!lastResult_.frames.empty())
    {
        setPreviewImages(lastResult_.frames.front().leftPreview, lastResult_.frames.front().rightPreview);
    }
}

void MainWindow::runCalibration()
{
    QApplication::setOverrideCursor(Qt::WaitCursor);
    QString error;
    lastResult_ = service_.runCalibration(makeRequest(), error);
    QApplication::restoreOverrideCursor();
    if (!error.isEmpty())
    {
        QMessageBox::warning(this, "标定", error);
        return;
    }
    populateTable(lastResult_);
    setResultText(lastResult_);
    for (const std::string& line : lastResult_.logs)
    {
        appendLog(QString::fromUtf8(line.c_str()));
    }
    if (!lastResult_.frames.empty())
    {
        setPreviewImages(lastResult_.frames.front().leftPreview, lastResult_.frames.front().rightPreview);
    }
}

void MainWindow::populateTable(const CalibrationResult& result)
{
    frameTable_->setRowCount(static_cast<int>(result.frames.size()));
    for (int row = 0; row < static_cast<int>(result.frames.size()); ++row)
    {
        const FrameReport& frame = result.frames[static_cast<size_t>(row)];
        const QStringList values = QStringList()
            << QString::number(frame.displayIndex)
            << yesNo(frame.leftCornersFound)
            << (frame.rightPath.empty() ? "-" : yesNo(frame.rightCornersFound))
            << (frame.leftCornerOrderResolved ? yesNo(frame.leftCornerOrderReversed) : "未解析")
            << (frame.rightPath.empty() ? "-" :
                (frame.rightCornerOrderResolved ? yesNo(frame.rightCornerOrderReversed) : "未解析"))
            << QString::number(frame.leftBlur, 'f', 1)
            << QString::number(frame.rightBlur, 'f', 1)
            << QString::number(frame.leftMean, 'f', 1)
            << QString::number(frame.rightMean, 'f', 1)
            << QString::number(frame.stereoEpipolarErrorPx, 'f', 3)
            << QString::number(frame.handEyeTranslationConsistencyMm, 'f', 3)
            << QString::number(frame.handEyeRotationConsistencyDeg, 'f', 3)
            << yesNo(frame.recommendedRetake)
            << QString::fromStdString(frame.message);
        for (int col = 0; col < values.size(); ++col)
        {
            frameTable_->setItem(row, col, new QTableWidgetItem(values[col]));
        }
    }
}

void MainWindow::showFramePreview(int row)
{
    if (row < 0 || row >= static_cast<int>(lastResult_.frames.size()))
    {
        return;
    }
    const FrameReport& frame = lastResult_.frames[static_cast<size_t>(row)];
    setPreviewImages(frame.leftPreview, frame.rightPreview);
}

void MainWindow::setPreviewImages(const cv::Mat& left, const cv::Mat& right)
{
    const QSize halfSize(620, 330);
    QPixmap leftPixmap = CvQtBridge::matToPixmap(left, halfSize);
    QPixmap rightPixmap = CvQtBridge::matToPixmap(right, halfSize);
    if (!leftPixmap.isNull())
    {
        leftPreviewLabel_->setPixmap(leftPixmap);
    }
    else
    {
        leftPreviewLabel_->setText("左图预览");
    }
    if (!rightPixmap.isNull())
    {
        rightPreviewLabel_->setPixmap(rightPixmap);
    }
    else
    {
        rightPreviewLabel_->setText("右图预览");
    }
}

void MainWindow::setResultText(const CalibrationResult& result)
{
    std::ostringstream out;
    out << "整体质量通过：" << yesNoUtf8(result.success) << "\n";
    const QByteArray poseTypeText = robotPoseTypeCombo_->currentText().toUtf8();
    out << "机器人姿态定义：" << poseTypeText.constData() << "\n\n";
    out << "左相机单目标定成功：" << yesNoUtf8(result.monoLeft.success)
        << "，有效帧数：" << result.monoLeft.validFrames
        << "，RMS：" << result.monoLeft.rms << "\n";
    appendMat(out, "左相机内参矩阵 CameraMatrix_L", result.monoLeft.cameraMatrix);
    appendMat(out, "左相机畸变系数 DistCoeffs_L", result.monoLeft.distCoeffs);
    out << "\n右相机单目标定成功：" << yesNoUtf8(result.monoRight.success)
        << "，有效帧数：" << result.monoRight.validFrames
        << "，RMS：" << result.monoRight.rms << "\n";
    appendMat(out, "右相机内参矩阵 CameraMatrix_R", result.monoRight.cameraMatrix);
    appendMat(out, "右相机畸变系数 DistCoeffs_R", result.monoRight.distCoeffs);
    out << "\n双目已求解：" << yesNoUtf8(result.stereo.computed)
        << "，质量通过：" << yesNoUtf8(result.stereo.success)
        << "，有效图像对：" << result.stereo.validPairs
        << "，RMS：" << result.stereo.stereoRms
        << "，平均/最大极线误差（px）：" << result.stereo.meanEpipolarErrorPx
        << " / " << result.stereo.maxEpipolarErrorPx << "\n";
    out << "双目质量说明：" << result.stereo.qualityMessage << "\n";
    out << "180°方向已解析图像对：" << result.stereo.orderResolvedPairs
        << " / " << result.stereo.validPairs << "\n";
    out << "左右角点相对方向已自动调整帧：";
    for (int index : result.stereo.relativeCornerOrderAdjustedIndices)
    {
        out << " " << index;
    }
    out << "\n";
    appendMat(out, "双目旋转矩阵 R", result.stereo.R);
    appendMat(out, "双目平移向量 T", result.stereo.T);
    appendMat(out, "本质矩阵 E", result.stereo.E);
    appendMat(out, "基础矩阵 F", result.stereo.F);
    out << "\n手眼已求解：" << yesNoUtf8(result.handEye.computed)
        << "，质量通过：" << yesNoUtf8(result.handEye.success)
        << "，方法：" << result.handEye.methodName
        << "，有效帧数：" << result.handEye.validFrames
        << "，坐标系：原始左相机" << "\n";
    out << "手眼质量说明：" << result.handEye.qualityMessage << "\n";
    out << "多轴运动充分：" << yesNoUtf8(result.handEye.motionDiversityPassed)
        << "，最大相对旋转：" << result.handEye.maxRelativeRotationDeg
        << "°，最大旋转轴夹角：" << result.handEye.maxRotationAxisSeparationDeg << "°\n";
    out << "手眼平移一致性（均值/标准差/最大值，mm）："
        << result.handEye.transMean << " / "
        << result.handEye.transStd << " / "
        << result.handEye.transMax << "\n";
    out << "手眼旋转一致性（均值/标准差/最大值，°）："
        << result.handEye.rotMeanDeg << " / "
        << result.handEye.rotStdDeg << " / "
        << result.handEye.rotMaxDeg << "\n";
    appendMat(out, "手眼旋转矩阵 R_cam2flange", result.handEye.R_cam2flange);
    appendMat(out, "手眼平移向量 t_cam2flange", result.handEye.t_cam2flange);
    appendMat(out, "手眼齐次矩阵 T_cam2flange", result.handEye.T_cam2flange);
    appendMat(out, "校正左相机到位姿末端 T_rectifiedCam2flange（供 Q 重建结果使用）",
        result.handEye.T_rectifiedCam2flange);
    out << "注意：若输入的是 TCP/end 位姿，旧字段 cam2flange 的实际含义是 camera→TCP/end。\n";

    out << "\n建议重拍帧序号：";
    if (result.retakeFrameIndices.empty())
    {
        out << "无";
    }
    else
    {
        for (int index : result.retakeFrameIndices)
        {
            out << " " << index;
        }
    }
    out << "\n";
    const std::string text = out.str();
    resultText_->setPlainText(QString::fromUtf8(text.c_str()));
}

void MainWindow::appendLog(const QString& text)
{
    logText_->appendPlainText(text);
}
}
