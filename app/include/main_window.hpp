#pragma once

#include "hardware_hal.hpp"
#include "speed_tracker.hpp"

#include <QElapsedTimer>
#include <QMainWindow>
#include <QString>

#include <memory>

class QCheckBox;
class QCloseEvent;
class QDoubleSpinBox;
class QLabel;
class QPushButton;
class QTimer;
class CaptureWorker;
class VideoCanvasWidget;

struct AppOptions {
    QString source;
    QString param;
    QString bin;
    QString labels;
    QString members;
    TrackerSettings tracking;
    float conf_threshold = 0.45f;
    int threads = 2;
    bool live_track = false;
};

class MainWindow final : public QMainWindow {
    Q_OBJECT
public:
    MainWindow(const AppOptions& options, std::shared_ptr<HardwareHAL> hw,
               QWidget* parent = nullptr);
    ~MainWindow() override;
    void shutdownHardware();

protected:
    void closeEvent(QCloseEvent* event) override;

private:
    void buildUi();
    void tick();
    void updateReadings();
    void updateHardware();
    void acknowledge(bool by_key);
    void togglePause();
    void stop();

    AppOptions options_;
    std::shared_ptr<HardwareHAL> hw_;
    SpeedTracker tracker_;
    std::unique_ptr<CaptureWorker> worker_;
    QTimer* timer_ = nullptr;
    QElapsedTimer clock_;
    qint64 fps_start_ = 0;
    qint64 last_frame_ = -1;
    qint64 key_notice_until_ = 0;
    int frames_ = 0;
    double fps_ = 0.0;
    bool paused_ = false;
    bool stopped_ = false;
    bool compact_ = false;
    VideoCanvasWidget* canvas_ = nullptr;
    QLabel* current_ = nullptr;
    QLabel* detail_ = nullptr;
    QLabel* peak_ = nullptr;
    QLabel* alarm_ = nullptr;
    QDoubleSpinBox* threshold_ = nullptr;
    QDoubleSpinBox* scale_ = nullptr;
    QCheckBox* filter_ = nullptr;
    QLabel* mode_ = nullptr;
    QLabel* hardware_ = nullptr;
    QLabel* led_ = nullptr;
    QLabel* buzzer_ = nullptr;
    QLabel* error_ = nullptr;
    QPushButton* pause_ = nullptr;
    QLabel* model_status_ = nullptr;
    QLabel* performance_ = nullptr;
};
