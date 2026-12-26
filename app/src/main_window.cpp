#include "main_window.hpp"
#include "live_tracker.hpp"

#include <QCheckBox>
#include <QCloseEvent>
#include <QColor>
#include <QDialog>
#include <QDoubleSpinBox>
#include <QFont>
#include <QFontMetrics>
#include <QFormLayout>
#include <QFrame>
#include <QGridLayout>
#include <QGroupBox>
#include <QGuiApplication>
#include <QHBoxLayout>
#include <QImage>
#include <QLabel>
#include <QPaintEvent>
#include <QPainter>
#include <QPen>
#include <QPointF>
#include <QPushButton>
#include <QRectF>
#include <QScreen>
#include <QScrollArea>
#include <QSizeF>
#include <QSizePolicy>
#include <QSpinBox>
#include <QStatusBar>
#include <QStringList>
#include <QTimer>
#include <QVBoxLayout>
#include <QWidget>

#include <opencv2/core/version.hpp>
#include <opencv2/imgproc.hpp>
#include <opencv2/videoio.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <exception>
#include <initializer_list>
#include <iostream>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <utility>
#include <vector>

struct FramePacket {
    QImage image;
    DetectionResult detection;
    QString target;
    QString source_message;
    QString model_error;
    bool model_loaded = false;
    bool live = false;
    bool discontinuity = false;
    double timestamp = 0.0;
};

namespace {
using Clock = std::chrono::steady_clock;

const QString missingModel = QStringLiteral("模型未加载（请先运行 export_ncnn.py 导出 model.param/bin）");

QString decimal(double value)
{
    return QString::number(value, 'f', 1);
}

QImage rgbImage(const cv::Mat& frame)
{
    if (frame.empty() || frame.depth() != CV_8U)
        return {};
    int conversion;
    switch (frame.channels()) {
    case 1: conversion = cv::COLOR_GRAY2RGB; break;
    case 3: conversion = cv::COLOR_BGR2RGB; break;
    case 4: conversion = cv::COLOR_BGRA2RGB; break;
    default: return {};
    }
    QImage image(frame.cols, frame.rows, QImage::Format_RGB888);
    if (!image.isNull()) {
        cv::Mat pixels(frame.rows, frame.cols, CV_8UC3, image.bits(), image.bytesPerLine());
        cv::cvtColor(frame, pixels, conversion);
    }
    return image;
}

QLabel* makeLabel(const QString& text, const char* name = "caption")
{
    auto* label = new QLabel(text);
    label->setTextFormat(Qt::PlainText);
    label->setObjectName(QString::fromLatin1(name));
    return label;
}

void indicator(QLabel* label, const QString& value, bool active)
{
    if (label->text() == value)
        return;
    label->setText(value);
    label->setStyleSheet(active ? "color:#54efb6;font-weight:bold;" : "color:#9bafc4;");
}
}

// The worker exclusively owns VideoCapture and ncnn. One queued image bounds
// memory and backpressure prevents file playback from skipping measurements.
class CaptureWorker final {
public:
    explicit CaptureWorker(AppOptions options) : options_(std::move(options)),
        thread_(&CaptureWorker::run, this) {}

    ~CaptureWorker() { stop(); }

    void stop()
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
        }
        changed_.notify_all();
        if (thread_.joinable())
            thread_.join();
    }

    void setPaused(bool paused)
    {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            paused_ = paused;
        }
        changed_.notify_all();
    }

    bool take(FramePacket& packet)
    {
        std::lock_guard<std::mutex> lock(mutex_);
        if (!pending_ || paused_)
            return false;
        packet = std::move(*pending_);
        pending_.reset();
        changed_.notify_one();
        return true;
    }

private:
    bool waitUntil(Clock::time_point deadline)
    {
        std::unique_lock<std::mutex> lock(mutex_);
        changed_.wait_until(lock, deadline, [this] { return stopping_; });
        changed_.wait(lock, [this] { return stopping_ || (!paused_ && !pending_); });
        return !stopping_;
    }

    void publish(FramePacket packet, const Detector& detector, const LiveTracker* live = nullptr)
    {
        packet.model_loaded = live ? live->ready() : detector.isLoaded();
        packet.model_error = QString::fromStdString(live ? live->error() : detector.lastError());
        std::lock_guard<std::mutex> lock(mutex_);
        pending_ = std::move(packet);
    }

    bool open(cv::VideoCapture& capture, const std::string& source, bool camera, bool stream)
    {
        if (camera)
            return capture.open(std::stoi(source));
#if CV_VERSION_MAJOR > 4 || (CV_VERSION_MAJOR == 4 && CV_VERSION_MINOR >= 6)
        if (stream) {
            const std::vector<int> timeouts{
                cv::CAP_PROP_OPEN_TIMEOUT_MSEC, 3000, cv::CAP_PROP_READ_TIMEOUT_MSEC, 2000
            };
            return capture.open(source, cv::CAP_ANY, timeouts);
        }
#else
        (void)stream;
#endif
        return capture.open(source);
    }

    void run()
    {
        Detector detector;
        detector.load(options_.param.toStdString(), options_.bin.toStdString(),
                      options_.labels.toStdString(), options_.threads, options_.conf_threshold);
        if (!detector.isLoaded())
            std::cerr << missingModel.toStdString() << "，" << detector.lastError() << '\n';
        FramePacket initial;
        initial.source_message = "正在连接视频源";
        publish(std::move(initial), detector);

        const std::string source = options_.source.toStdString();
        const bool camera = !source.empty() && source.find_first_not_of("0123456789") == std::string::npos;
        const bool stream = source.find("://") != std::string::npos;
        const bool file = !camera && !stream;
        std::unique_ptr<LiveTracker> live;
        if (camera && options_.live_track) {
            cv::setNumThreads(1);
            live = std::make_unique<LiveTracker>(detector);
        }
        cv::VideoCapture capture;
        auto deadline = Clock::now();
        bool reset = true;
        double period = 1.0 / 30.0;
        double media_time = -1.0;

        while (waitUntil(deadline)) {
            FramePacket packet;
            try {
                if (!capture.isOpened()) {
                    if (!open(capture, source, camera, stream)) {
                        packet.source_message = "视频源打开失败，请检查地址、设备和权限。正在重试";
                    } else {
                        reset = true;
                        media_time = -1.0;
                        if (file) {
                            const double rate = capture.get(cv::CAP_PROP_FPS);
                            period = std::isfinite(rate) && rate >= 0.001 ? 1.0 / rate : 1.0 / 30.0;
                        }
                    }
                }
                cv::Mat frame;
                if (capture.isOpened() && (!capture.read(frame) || frame.empty())) {
                    if (file && media_time >= 0.0) {
                        // Reopening also works for backends without accurate seeking.
                        capture.release();
                        continue;
                    }
                    packet.source_message = "视频流断开，请检查视频源。正在重连";
                }
                if (!frame.empty() && packet.source_message.isEmpty()) {
                    const auto acquired = Clock::now();
                    packet.live = !file;
                    packet.discontinuity = reset;
                    reset = false;
                    if (file) {
                        const double pts = capture.get(cv::CAP_PROP_POS_MSEC) / 1000.0;
                        media_time = std::isfinite(pts) && pts > media_time
                            ? pts : (media_time < 0.0 ? 0.0 : media_time + period);
                        packet.timestamp = media_time;
                        const auto interval = std::chrono::duration_cast<Clock::duration>(
                            std::chrono::duration<double>(period));
                        deadline = packet.discontinuity ? acquired + interval :
                            std::max(deadline + interval, acquired);
                    } else {
                        packet.timestamp = std::chrono::duration<double>(acquired.time_since_epoch()).count();
                        deadline = acquired;
                    }
                    packet.image = rgbImage(frame);
                    if (packet.image.isNull()) {
                        packet.source_message = "视频像素格式不受支持，请使用灰度、BGR 或 BGRA 视频";
                    } else {
                        packet.detection = live ? live->step(frame, packet.timestamp, packet.discontinuity)
                                                : detector.detect(frame);
                        if (packet.detection.has_target) {
                            packet.target = QString::fromStdString(detector.label(packet.detection.class_id))
                                + " " + decimal(packet.detection.confidence * 100.0) + "%";
                        }
                    }
                }
            } catch (const std::exception& e) {
                packet.source_message = "视频读取异常，正在重试";
                std::cerr << "视频源异常，" << e.what() << '\n';
            }
            if (!packet.source_message.isEmpty()) {
                capture.release();
                packet.discontinuity = true;
                deadline = Clock::now() + std::chrono::seconds(1);
            }
            publish(std::move(packet), detector, live.get());
        }
        capture.release();
    }

    const AppOptions options_;
    std::mutex mutex_;
    std::condition_variable changed_;
    std::optional<FramePacket> pending_;
    bool paused_ = false;
    bool stopping_ = false;
    std::thread thread_;
};

class VideoCanvasWidget final : public QWidget {
public:
    explicit VideoCanvasWidget(const SpeedTracker& tracker, QWidget* parent = nullptr)
        : QWidget(parent), tracker_(tracker)
    {
        setMinimumSize(280, 200);
        setSizePolicy(QSizePolicy::Expanding, QSizePolicy::Expanding);
        setAttribute(Qt::WA_OpaquePaintEvent);
        frame.source_message = "正在初始化视频与模型";
    }

    FramePacket frame;
    QString performance;
    bool paused = false;
    bool flash = false;
    bool waiting = true;

protected:
    void paintEvent(QPaintEvent*) override
    {
        QPainter painter(this);
        painter.setRenderHint(QPainter::Antialiasing);
        painter.setRenderHint(QPainter::SmoothPixmapTransform);
        painter.fillRect(rect(), QColor("#060d15"));
        const auto& speed = tracker_.state();
        const bool alarm = speed.alarm_latched;
        const QColor red("#ff435b");
        const QColor green("#35efac");
        QRectF viewport(rect());
        if (!frame.image.isNull()) {
            QSizeF fitted = frame.image.size();
            fitted.scale(size(), Qt::KeepAspectRatio);
            viewport.setSize(fitted);
            viewport.moveCenter(QRectF(rect()).center());
            painter.drawImage(viewport, frame.image);
            if (frame.detection.has_target) {
                const double sx = viewport.width() / frame.image.width();
                const double sy = viewport.height() / frame.image.height();
                auto map = [&](const cv::Point2f& p) {
                    return QPointF(viewport.x() + sx * p.x, viewport.y() + sy * p.y);
                };
                const QColor color = (alarm || speed.alarm_instant) ? red : green;
                const auto& history = tracker_.trajectory();
                painter.save();
                painter.setClipRect(viewport);
                for (std::size_t i = 0; i < history.size(); ++i) {
                    QColor trail = color;
                    trail.setAlphaF(0.12 + 0.86 * double(i + 1) / double(history.size()));
                    const QPointF point = map(history[i].center_px);
                    painter.setPen(QPen(trail, 2.5, Qt::SolidLine, Qt::RoundCap));
                    if (i)
                        painter.drawLine(map(history[i - 1].center_px), point);
                    painter.setBrush(trail);
                    painter.drawEllipse(point, 1.5, 1.5);
                }
                const auto& box = frame.detection.bbox_px;
                const QRectF bounds(viewport.left() + sx * box.x, viewport.top() + sy * box.y,
                                    sx * box.width, sy * box.height);
                painter.setPen(QPen(color, alarm ? 4.0 : 2.5));
                painter.setBrush(Qt::NoBrush);
                painter.drawRect(bounds);
                painter.setPen(QPen(QColor("#0b1723"), 1.5));
                painter.setBrush(color);
                painter.drawEllipse(map(frame.detection.center_px), 5.0, 5.0);
                painter.restore();

                const QString text = frame.target + "  |  " + decimal(speed.speed_cm_s) + " cm/s";
                const qreal w = std::min(viewport.width(), qreal(painter.fontMetrics().size(0, text).width() + 22));
                const qreal x = std::clamp(bounds.left(), viewport.left(),
                                           std::max(viewport.left(), viewport.right() - w));
                const double top = bounds.top() - 35.0;
                const double y = top >= viewport.top() + 45.0 ? top :
                    std::min(viewport.bottom() - 32.0, bounds.bottom() + 5.0);
                badge(painter, QRectF(x, y, w, 32.0), text, color);
            }
        }

        if (!performance.isEmpty()) {
            const int w = painter.fontMetrics().size(0, performance).width() + 24;
            badge(painter, QRectF(12, 12, w, 30), performance, QColor("#e5f2ff"));
        }
        if (paused)
            badge(painter, QRectF(width() - 98, 12, 86, 30), "已暂停", QColor("#ffd174"));

        QStringList notices;
        if (!frame.source_message.isEmpty())
            notices << frame.source_message;
        if (!waiting && !frame.model_loaded)
            notices << missingModel;
        if (!notices.isEmpty()) {
            const QString text = notices.join("\n");
            const int width_limit = std::max(100, width() - 64);
            const int flags = Qt::AlignCenter | Qt::TextWordWrap;
            const QRect extent = painter.fontMetrics().boundingRect(
                QRect(0, 0, width_limit, height()), flags, text);
            const int h = extent.height() + 30;
            const int y = frame.image.isNull() ? (height() - h) / 2 : height() - h - (alarm ? 70 : 18);
            badge(painter, QRectF(18, y, width() - 36, h), text, QColor("#ffdb91"));
        }
        if (alarm) {
            const QColor edge = flash ? red : QColor(255, 67, 91, 105);
            painter.setPen(QPen(edge, 6));
            painter.setBrush(Qt::NoBrush);
            painter.drawRect(rect().adjusted(3, 3, -3, -3));
            QFont bold = painter.font();
            bold.setBold(true);
            bold.setPixelSize(17);
            painter.setFont(bold);
            badge(painter, QRectF(12, height() - 54, width() - 24, 40),
                  "超速报警已触发！请手动解除报警", Qt::white, QColor(198, 27, 57, 235));
        }
    }

private:
    static void badge(QPainter& painter, const QRectF& area, const QString& text,
                      const QColor& foreground, const QColor& background = QColor(8, 20, 34, 216))
    {
        painter.setPen(Qt::NoPen);
        painter.setBrush(background);
        painter.drawRoundedRect(area, 7, 7);
        painter.setPen(foreground);
        painter.drawText(area.adjusted(8, 1, -8, -1), Qt::AlignCenter | Qt::TextWordWrap, text);
    }

    const SpeedTracker& tracker_;
};

MainWindow::MainWindow(const AppOptions& options, std::shared_ptr<HardwareHAL> hw, QWidget* parent)
    : QMainWindow(parent), options_(options), hw_(std::move(hw)), tracker_(options.tracking)
{
    buildUi();
    clock_.start();
    updateReadings();
    updateHardware();
    worker_ = std::make_unique<CaptureWorker>(options_);
    timer_ = new QTimer(this);
    timer_->setTimerType(Qt::PreciseTimer);
    connect(timer_, &QTimer::timeout, this, &MainWindow::tick);
    timer_->start(16);
}

MainWindow::~MainWindow()
{
    stop();
}

void MainWindow::buildUi()
{
    setWindowTitle("智能目标测速与超速报警系统");
    auto* screen = QGuiApplication::primaryScreen();
    compact_ = screen && screen->geometry().height() <= 540;
    setStyleSheet(R"QSS(
        QMainWindow, QWidget#root, QScrollArea, QDialog { background:#09121e; color:#eff6ff; }
        QLabel, QGroupBox, QCheckBox { color:#e2effb; background:transparent; }
        QLabel#caption { color:#a2b8cd; }
        QLabel#title { color:#f4f9ff; font-size:20px; font-weight:bold; }
        QLabel#members { color:#bcd0e3; font-size:14px; }
        QLabel#current { color:#4df1bd; font-size:40px; font-weight:bold; }
        QLabel#peak { color:#f2f7fc; font-size:15px; font-weight:bold; }
        QWidget#panel { background:#111f30; border-radius:10px; }
        QGroupBox { border:1px solid #30435a; border-radius:7px; margin-top:9px;
                    padding-top:8px; font-weight:bold; }
        QGroupBox::title { subcontrol-origin:margin; left:10px; padding:0 5px; color:#a9c7e0; }
        QDoubleSpinBox, QSpinBox { background:#0b1725; color:#ecf7ff; padding:4px 6px;
                         border:1px solid #405674; border-radius:5px; min-height:21px; }
        QDoubleSpinBox:focus, QSpinBox:focus, QPushButton:focus { border:1px solid #59d6ed; }
        QCheckBox { spacing:6px; font-size:13px; }
        QCheckBox::indicator { width:17px; height:17px; }
        QPushButton { color:#e8f1fc; background:#263d57; border:1px solid #39536e;
                      min-height:32px; border-radius:6px; padding:0 8px; font-weight:bold; }
        QPushButton#reset { background:#145552; border-color:#227c74; color:#dcfff5; }
        QPushButton:hover, QPushButton#reset:hover { background:#306676; }
        QPushButton:pressed, QPushButton#reset:pressed { background:#163648; }
        QStatusBar { background:#101f30; color:#acc6dc; font-size:12px; }
        QStatusBar QLabel { font-size:12px; color:#b6cbe0; }
        QStatusBar::item { border:0; }
        QScrollArea { border:0; }
        QScrollBar:vertical { background:#101e2f; width:8px; }
        QScrollBar::handle:vertical { background:#41607c; min-height:30px; border-radius:4px; }
    )QSS");

    if (compact_) {
        setStyleSheet(styleSheet() + R"QSS(
            QLabel#title { font-size:18px; }
            QLabel#current { font-size:32px; }
            QLabel#members { color:#e2effb; font-size:14px; }
            QDoubleSpinBox, QSpinBox { min-height:22px; padding:3px 5px; }
            QPushButton { min-height:28px; padding:0 8px; }
            QGroupBox { margin-top:7px; padding-top:5px; }
            QLabel#device { font-size:13px; }
        )QSS");
    }
    auto* root = new QWidget;
    root->setObjectName("root");
    setCentralWidget(root);
    auto* layout = new QVBoxLayout(root);
    if (compact_)
        layout->setContentsMargins(7, 4, 7, 4);
    else
        layout->setContentsMargins(12, 8, 12, 8);
    layout->setSpacing(compact_ ? 4 : 8);
    auto* header = new QHBoxLayout;
    header->addWidget(makeLabel(windowTitle(), "title"));
    header->addStretch();
    auto* members = makeLabel("完成者  " + options_.members, "members");
    members->setWordWrap(!compact_);
    members->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
    header->addWidget(members);
    if (compact_) {
        auto* exit = new QPushButton("退出");
        connect(exit, &QPushButton::clicked, this, &QWidget::close);
        header->addSpacing(5);
        header->addWidget(exit);
    }
    layout->addLayout(header);

    auto* body = new QHBoxLayout;
    body->setSpacing(compact_ ? 6 : 10);
    layout->addLayout(body, 1);
    canvas_ = new VideoCanvasWidget(tracker_);
    body->addWidget(canvas_, 1);
    auto* scroll = new QScrollArea;
    scroll->setWidgetResizable(true);
    scroll->setFrameShape(QFrame::NoFrame);
    scroll->setHorizontalScrollBarPolicy(Qt::ScrollBarAlwaysOff);
    scroll->setFixedWidth(compact_ ? 302 : 362);
    auto* panel = new QWidget;
    panel->setObjectName("panel");
    auto* controls = new QVBoxLayout(panel);
    if (compact_)
        controls->setContentsMargins(9, 4, 9, 5);
    else
        controls->setContentsMargins(12, 9, 12, 10);
    controls->setSpacing(compact_ ? 3 : 6);
    scroll->setWidget(panel);
    auto* side = new QVBoxLayout;
    side->setSpacing(4);
    side->addWidget(scroll, 1);
    body->addLayout(side);

    auto* speed_row = new QHBoxLayout;
    speed_row->addWidget(makeLabel("当前速度"));
    speed_row->addStretch();
    current_ = makeLabel("0.0", "current");
    speed_row->addWidget(current_);
    speed_row->addWidget(makeLabel("cm/s"), 0, Qt::AlignVCenter);
    controls->addLayout(speed_row);
    detail_ = makeLabel("");
    detail_->setWordWrap(true);
    controls->addWidget(detail_);
    auto* max_row = new QHBoxLayout;
    max_row->addWidget(makeLabel("历史最大速度"));
    max_row->addStretch();
    peak_ = makeLabel("", "peak");
    max_row->addWidget(peak_);
    controls->addLayout(max_row);
    alarm_ = makeLabel("", "alarm");
    alarm_->setAlignment(Qt::AlignCenter);
    alarm_->setMinimumHeight(compact_ ? 28 : 34);
    controls->addWidget(alarm_);

    auto* fields = new QGridLayout;
    fields->setVerticalSpacing(5);
    const auto field = [fields](int row, const QString& name, const QString& unit,
                                double step, double value) {
        auto* spin = new QDoubleSpinBox;
        spin->setDecimals(2);
        spin->setRange(1.0, 500.0);
        spin->setSingleStep(step);
        spin->setValue(value);
        spin->setSuffix(" " + unit);
        spin->setKeyboardTracking(false);
        auto* label = makeLabel(name);
        label->setBuddy(spin);
        fields->addWidget(label, row, 0);
        fields->addWidget(spin, row, 1);
        return spin;
    };
    fields->setColumnStretch(1, 1);
    threshold_ = field(0, "报警阈值", "cm/s", 1.0, options_.tracking.alarm_threshold_cm_s);
    scale_ = field(1, "平面比例尺", "px/cm", 0.5, options_.tracking.px_per_cm);
    controls->addLayout(fields);
    filter_ = new QCheckBox;
    filter_->setChecked(options_.tracking.filter_enabled);
    controls->addWidget(filter_);
    mode_ = makeLabel("");
    auto* mode_row = new QHBoxLayout;
    auto* tune = new QPushButton("调参");
    mode_row->addWidget(mode_, 1);
    mode_row->addWidget(tune);
    controls->addLayout(mode_row);

    auto* tuning = new QDialog(this);
    tuning->setWindowTitle("测速参数 · 修改立即生效");
    auto* form = new QFormLayout(tuning);
    auto realField = [form](const QString& name, double low, double high, double step,
                            int digits, double value) {
        auto* spin = new QDoubleSpinBox;
        spin->setDecimals(digits);
        spin->setRange(low, high);
        spin->setSingleStep(step);
        spin->setKeyboardTracking(false);
        spin->setValue(value);
        form->addRow(name, spin);
        return spin;
    };
    auto frameField = [form](const QString& name, int value) {
        auto* spin = new QSpinBox;
        spin->setRange(1, 999);
        spin->setValue(value);
        spin->setKeyboardTracking(false);
        form->addRow(name, spin);
        return spin;
    };
    const auto& initial = tracker_.settings();
    auto* window = realField("滑动时间窗 (s)", 0.001, 0.5, 0.01, 3, initial.window_sec);
    auto* deadzone = realField("静止死区 (px/s)", 0.0, 9999.0, 1.0, 1, initial.deadzone_px_s);
    auto* alpha = realField("EMA 平滑系数", 0.0, 1.0, 0.05, 2, initial.ema_alpha);
    auto* confirm = frameField("连续超速确认帧数", initial.confirm_frames);
    auto* lost = frameField("丢帧重置帧数", initial.max_lost_frames);
    auto* done = new QPushButton("完成");
    form->addRow(done);
    connect(done, &QPushButton::clicked, tuning, &QDialog::accept);
    connect(tune, &QPushButton::clicked, tuning, [tuning] {
        tuning->show();
        tuning->raise();
        tuning->activateWindow();
    });

    auto* devices = new QGroupBox("外设状态");
    auto* device_grid = new QGridLayout(devices);
    if (compact_)
        device_grid->setContentsMargins(7, 8, 7, 4);
    else
        device_grid->setContentsMargins(10, 12, 10, 8);
    device_grid->setVerticalSpacing(compact_ ? 1 : 5);
    auto addDevice = [device_grid](int row, const QString& name) {
        auto* value = makeLabel("", "device");
        value->setAlignment(Qt::AlignRight | Qt::AlignVCenter);
        device_grid->addWidget(makeLabel(name), row, 0);
        device_grid->addWidget(value, row, 1);
        return value;
    };
    hardware_ = addDevice(0, compact_ ? "硬件模式" : "HAL 模式");
    led_ = addDevice(1, compact_ ? "LED1–4" : "LED1–4  /dev/ledtest");
    buzzer_ = addDevice(2, compact_ ? "蜂鸣器" : "蜂鸣器  /dev/input/event1");
    error_ = makeLabel("", "deviceError");
    error_->setWordWrap(true);
    error_->setStyleSheet("color:#ffac78;");
    device_grid->addWidget(error_, 3, 0, 1, 2);
    controls->addWidget(devices);
    controls->addStretch();
    auto* actions = new QHBoxLayout;
    auto* reset = new QPushButton(hw_->state().key1_ready
        ? "重置峰值 / 解除报警  ·  KEY1" : "重置最大速度 / 解除报警");
    reset->setObjectName("reset");
    pause_ = new QPushButton("暂停");
    actions->addWidget(reset, 1);
    actions->addWidget(pause_);
    if (compact_)
        side->addLayout(actions);
    else
        controls->addLayout(actions);

    auto* status = statusBar();
    status->setSizeGripEnabled(false);
    if (!compact_)
        status->addPermanentWidget(makeLabel("完成者  " + options_.members));
    auto* source = makeLabel((options_.live_track ? "USB 摄像头  /dev/video" : "视频源  ") + options_.source);
    source->setToolTip(options_.source);
    source->setSizePolicy(QSizePolicy::Ignored, QSizePolicy::Preferred);
    source->setMinimumWidth(70);
    status->addPermanentWidget(source, 1);
    model_status_ = makeLabel("正在加载模型");
    performance_ = makeLabel("");
    status->addPermanentWidget(model_status_);
    status->addPermanentWidget(performance_);

    auto applySettings = [this, window, deadzone, alpha, confirm, lost] {
        auto settings = tracker_.settings();
        settings.alarm_threshold_cm_s = threshold_->value();
        settings.px_per_cm = scale_->value();
        settings.filter_enabled = filter_->isChecked();
        settings.window_sec = window->value();
        settings.deadzone_px_s = deadzone->value();
        settings.ema_alpha = alpha->value();
        settings.confirm_frames = confirm->value();
        settings.max_lost_frames = lost->value();
        tracker_.setSettings(settings);
        updateReadings();
        canvas_->update();
    };
    using ValueChanged = void (QDoubleSpinBox::*)(double);
    for (auto* spin : {threshold_, scale_, window, deadzone, alpha})
        connect(spin, static_cast<ValueChanged>(&QDoubleSpinBox::valueChanged), this, applySettings);
    using CountChanged = void (QSpinBox::*)(int);
    for (auto* spin : {confirm, lost})
        connect(spin, static_cast<CountChanged>(&QSpinBox::valueChanged), this, applySettings);
    connect(filter_, &QCheckBox::toggled, this, applySettings);
    connect(reset, &QPushButton::clicked, this, [this] { acknowledge(false); });
    connect(pause_, &QPushButton::clicked, this, &MainWindow::togglePause);
    if (compact_) {
        setWindowState(windowState() | Qt::WindowFullScreen);
    } else if (screen) {
        const QSize available = screen->availableGeometry().size();
        resize(QSize(1280, 720).boundedTo(available));
        if (available.height() <= 720)
            setWindowState(windowState() | Qt::WindowMaximized);
    } else {
        resize(1280, 720);
    }
}

void MainWindow::acknowledge(bool by_key)
{
    const auto now = clock_.elapsed();
    const auto previous = tracker_.state();
    tracker_.resetMaxAndClearAlarm();
    hw_->updateAlarm(false, now);
    key_notice_until_ = by_key ? now + 3000 : 0;
    std::clog << "[reset] " << (by_key ? "KEY1" : "screen")
              << " alarm=" << previous.alarm_latched << " peak=" << previous.max_speed_cm_s
              << " LEDs=" << hw_->state().leds_on << " buzzer=" << hw_->state().buzzer_on << '\n';
    updateHardware();
    updateReadings();
    canvas_->update();
}

void MainWindow::tick()
{
    if (stopped_)
        return;
    const qint64 now = clock_.elapsed();
    bool refresh = false;
    const bool was_latched = tracker_.state().alarm_latched;
    if (key_notice_until_ && now >= key_notice_until_) {
        key_notice_until_ = 0;
        refresh = true;
    }
    if (!paused_ && worker_->take(canvas_->frame)) {
        const auto& packet = canvas_->frame;
        canvas_->waiting = false;
        if (packet.discontinuity || packet.image.isNull())
            tracker_.resetMotion();
        if (!packet.image.isNull()) {
            tracker_.update(packet.timestamp, packet.detection);
            ++frames_;
            last_frame_ = now;
        } else {
            last_frame_ = -1;
            fps_ = 0.0;
            frames_ = 0;
            fps_start_ = now;
        }
        model_status_->setText(packet.model_loaded ? QStringLiteral("模型已加载") : missingModel);
        model_status_->setToolTip(packet.model_error);
        refresh = true;
    }
    if (!paused_ && now - fps_start_ >= 1000) {
        fps_ = frames_ * 1000.0 / (now - fps_start_);
        fps_start_ = now;
        frames_ = 0;
        refresh = true;
    }
    if (!paused_ && last_frame_ >= 0 && canvas_->frame.live && now - last_frame_ > 500 &&
        !tracker_.trajectory().empty()) {
        tracker_.resetMotion();
        canvas_->frame.detection.has_target = false;
        canvas_->frame.target.clear();
        refresh = true;
    }
    if (!paused_ && last_frame_ >= 0 && now - last_frame_ > 2000 &&
        canvas_->frame.source_message.isEmpty()) {
        canvas_->frame.source_message = "等待新画面，请检查视频连接或推理耗时";
        refresh = true;
    }

    // The alarm clock runs independently of inference and remains live on pause.
    if (hw_->takeResetPress())
        acknowledge(true);
    const bool alarm = tracker_.state().alarm_latched;
    hw_->updateAlarm(alarm, now);
    if (alarm && !was_latched) {
        key_notice_until_ = 0;
        std::clog << "[alarm] cm/s=" << tracker_.state().speed_cm_s
                  << " threshold=" << tracker_.settings().alarm_threshold_cm_s
                  << " LEDs=" << hw_->state().leds_on << " buzzer=" << hw_->state().buzzer_on
                  << " ready=" << hw_->state().ready << '\n';
    }
    updateHardware();
    const bool flash = alarm && (now / 300) % 2 == 0;
    if (refresh)
        updateReadings();
    if (refresh || flash != canvas_->flash) {
        canvas_->flash = flash;
        canvas_->update();
    }
}

void MainWindow::updateReadings()
{
    const auto& speed = tracker_.state();
    const auto& packet = canvas_->frame;
    current_->setText(decimal(speed.speed_cm_s));
    const QString target = packet.detection.has_target ? packet.target : QStringLiteral("未检测到目标");
    detail_->setText(decimal(speed.speed_px_s) + " px/s     |     " + target);
    peak_->setText(decimal(speed.max_speed_cm_s) + " cm/s  /  " + decimal(speed.max_speed_px_s) + " px/s");
    const QString alarm_text = speed.alarm_latched ? "超速报警已触发！" :
        (key_notice_until_ ? "KEY1 已复位 · 峰值清零" : "运行正常");
    if (alarm_->text() != alarm_text) {
        alarm_->setText(alarm_text);
        alarm_->setStyleSheet(speed.alarm_latched
            ? "background:#c52a44;color:white;font-size:16px;font-weight:bold;border-radius:6px;"
            : "background:#103e38;color:#63efbc;font-size:16px;font-weight:bold;border-radius:6px;");
        current_->setStyleSheet(speed.alarm_latched ? "color:#ff6276;" : "color:#4df1bd;");
    }
    const auto& settings = tracker_.settings();
    filter_->setText((compact_ ? QStringLiteral("测速滤波  %1s · %2px/s · EMA")
                               : QStringLiteral("启用测速滤波 (%1s滑窗 + %2px/s死区 + EMA)"))
        .arg(settings.window_sec, 0, 'g', 4).arg(settings.deadzone_px_s, 0, 'g', 5));
    mode_->setText(!settings.filter_enabled ? QStringLiteral("帧间差分  ·  达阈值即报警") :
        (settings.confirm_frames == 1 ? QStringLiteral("平滑测速  ·  达阈值即报警") :
         QStringLiteral("平滑测速  ·  连续 %1 帧达标报警").arg(settings.confirm_frames)));
    canvas_->performance = (options_.live_track ? QStringLiteral("跟踪 ") : QString()) +
        decimal(fps_) + " FPS   |   推理 " +
        (packet.model_loaded && !packet.image.isNull() && packet.source_message.isEmpty()
            ? decimal(packet.detection.infer_ms) + " ms" : QStringLiteral("不可用"));
    performance_->setText(canvas_->performance);
}

void MainWindow::updateHardware()
{
    const HardwareState state = hw_->state();
    indicator(hardware_, QString::fromStdString(state.mode) + (state.ready ? " · 就绪" : " · 未就绪"),
              state.ready);
    indicator(led_, !state.ready ? "未知" : (state.leds_on ? "● ● ● ●  全亮" : "○ ○ ○ ○  全灭"),
              state.ready && state.leds_on);
    indicator(buzzer_, !state.ready ? "未知" : (state.buzzer_on ? "● 鸣叫中" : "○ 静音"),
              state.ready && state.buzzer_on);
    const QString message = QString::fromStdString(state.last_error);
    if (error_->text() != message)
        error_->setText(message);
    error_->setVisible(!message.isEmpty());
}

void MainWindow::togglePause()
{
    paused_ = !paused_;
    worker_->setPaused(paused_);
    canvas_->paused = paused_;
    pause_->setText(paused_ ? "继续" : "暂停");
    if (!paused_)
        tracker_.resetMotion();
    frames_ = 0;
    fps_ = 0.0;
    fps_start_ = clock_.elapsed();
    last_frame_ = -1;
    updateReadings();
    canvas_->update();
}

void MainWindow::shutdownHardware()
{
    stopped_ = true;
    if (timer_)
        timer_->stop();
    hw_->shutdown();
}

void MainWindow::stop()
{
    // Silence the board before waiting for any in-flight camera or network I/O.
    shutdownHardware();
    if (worker_)
        worker_->stop();
}

void MainWindow::closeEvent(QCloseEvent* event)
{
    stop();
    event->accept();
}
