#include "main_window.hpp"

#include <QApplication>
#include <QCommandLineOption>
#include <QCommandLineParser>
#include <QCoreApplication>
#include <QFile>
#include <QFont>
#include <QFontDatabase>
#include <QStringList>
#include <QTimer>

#include <cmath>
#include <csignal>
#include <cstdlib>
#include <iostream>
#include <memory>

namespace {
volatile std::sig_atomic_t g_quit_signal = 0;

void signalHandler(int signal_number)
{
    g_quit_signal = signal_number;
}

void selectChineseFont(QApplication& app)
{
    const QStringList available = QFontDatabase().families();
    const QStringList preferred = {
        "WenQuanYi Zen Hei", "Noto Sans CJK SC", "WQY Micro Hei", "PingFang SC",
        "Hiragino Sans GB", "Microsoft YaHei", "WenQuanYi Micro Hei"
    };
    QFont font = app.font();
    for (const auto& family : preferred) {
        if (available.contains(family, Qt::CaseInsensitive)) {
            font.setFamily(family);
            break;
        }
    }
    font.setPixelSize(14);
    app.setFont(font);
}

bool parseOptions(QApplication& app, AppOptions& options, bool& real_hw)
{
    QCommandLineParser parser;
    parser.setApplicationDescription("单目平面目标检测、实时测速与超速报警系统");
    parser.addOption(QCommandLineOption(QStringList{"h", "help"}, "显示命令行帮助并退出。"));
    parser.addOption(QCommandLineOption("source", "摄像头索引、本地视频或网络视频地址。",
                                        "0|video.mp4|http://ip:8080/video", "0"));
    parser.addOption(QCommandLineOption("param", "ncnn 模型结构文件。", "路径", "models/model.param"));
    parser.addOption(QCommandLineOption("bin", "ncnn 模型权重文件。", "路径", "models/model.bin"));
    parser.addOption(QCommandLineOption("labels", "UTF-8 中文类别文件。", "路径", "models/labels_zh.txt"));
    parser.addOption(QCommandLineOption("members", "完成者姓名和学号，优先于 .members.local。", "文本",
                                        QStringLiteral("未设置（--members）")));
    parser.addOption(QCommandLineOption("px-per-cm", "平面比例尺，1 至 500 px/cm。", "数值", "20.0"));
    parser.addOption(QCommandLineOption("threshold", "报警阈值，1 至 500 cm/s。", "数值", "30.0"));
    parser.addOption(QCommandLineOption("conf-thresh", "前景置信度阈值，0 至 1。", "数值", "0.45"));
    parser.addOption(QCommandLineOption("threads", "ncnn 推理线程数，正整数。", "整数", "2"));
    parser.addOption(QCommandLineOption("no-filter", "关闭滤波，使用原始帧间差分测速。"));
    parser.addOption(QCommandLineOption("live-track", "USB 摄像头异步识别，帧间跟踪测速。"));
    parser.addOption(QCommandLineOption("real-hw", "强制使用 i.MX6 实机外设。"));
    parser.addOption(QCommandLineOption("mock-hw", "强制使用模拟外设。"));
    if (!parser.parse(app.arguments())) {
        std::cerr << "参数错误，" << parser.errorText().toStdString() << '\n';
        return false;
    }
    if (parser.isSet("help"))
        parser.showHelp(0);
    if (!parser.positionalArguments().isEmpty() ||
        (parser.isSet("real-hw") && parser.isSet("mock-hw"))) {
        std::cerr << "不接受位置参数，--real-hw 与 --mock-hw 也不能同时使用。\n";
        return false;
    }

    options.source = parser.value("source").trimmed();
    options.live_track = parser.isSet("live-track");
    options.param = parser.value("param");
    options.bin = parser.value("bin");
    options.labels = parser.value("labels");
    options.members = parser.value("members").trimmed();
    QFile membersFile(QStringLiteral(".members.local"));
    if (!parser.isSet("members") && membersFile.exists()) {
        if (!membersFile.open(QIODevice::ReadOnly | QIODevice::Text)) {
            std::cerr << "无法读取 .members.local：" << membersFile.errorString().toStdString() << '\n';
            return false;
        }
        options.members = QString::fromUtf8(membersFile.readLine()).trimmed();
    }
    options.tracking.filter_enabled = !parser.isSet("no-filter");
    real_hw = parser.isSet("real-hw") || (!parser.isSet("mock-hw") && DEFAULT_USE_IMX6_HW);
    bool valid = false;
    options.threads = parser.value("threads").toInt(&valid);
    if (!valid || options.threads <= 0 || options.source.isEmpty() || options.members.isEmpty()) {
        std::cerr << "线程数必须是正整数，视频源和完成者信息不能为空。\n";
        return false;
    }
    auto number = [&parser](const QString& key, double low, double high, double& target) {
        bool ok = false;
        const double value = parser.value(key).toDouble(&ok);
        if (!ok || !std::isfinite(value) || value < low || value > high) {
            std::cerr << "--" << key.toStdString() << " 取值应在 " << low << " 至 " << high << " 之间。\n";
            return false;
        }
        target = value;
        return true;
    };
    double conf = 0.0;
    if (!number("px-per-cm", 1.0, 500.0, options.tracking.px_per_cm) ||
        !number("threshold", 1.0, 500.0, options.tracking.alarm_threshold_cm_s) ||
        !number("conf-thresh", 0.0, 1.0, conf))
        return false;
    options.conf_threshold = static_cast<float>(conf);
    return true;
}
}

int main(int argc, char* argv[])
{
    std::signal(SIGINT, signalHandler);
    std::signal(SIGTERM, signalHandler);
    QApplication::setAttribute(Qt::AA_EnableHighDpiScaling);
    QApplication::setAttribute(Qt::AA_UseHighDpiPixmaps);
    QApplication app(argc, argv);
    QApplication::setApplicationName("imx6_speed_detector");
    selectChineseFont(app);
    AppOptions options;
    bool real_hw = false;
    if (!parseOptions(app, options, real_hw))
        return EXIT_FAILURE;

    std::shared_ptr<HardwareHAL> hw;
    if (real_hw)
        hw = std::make_shared<Imx6HardwareHAL>();
    else
        hw = std::make_shared<MockHardwareHAL>();
    if (!hw->init())
        std::cerr << "外设初始化失败，" << hw->state().last_error << '\n';

    MainWindow window(options, hw);
    QTimer signal_timer;
    signal_timer.setTimerType(Qt::PreciseTimer);
    QObject::connect(&signal_timer, &QTimer::timeout, &window, [&] {
        if (g_quit_signal) {
            signal_timer.stop();
            window.shutdownHardware();
            window.close();
            app.quit();
        }
    });
    QObject::connect(&app, &QCoreApplication::aboutToQuit, &window, &MainWindow::shutdownHardware);
    signal_timer.start(50);
    window.show();
    const int code = app.exec();
    hw->shutdown();
    return code;
}
