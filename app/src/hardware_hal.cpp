#include "hardware_hal.hpp"

#include <iostream>

#ifdef __linux__
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <glob.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <unistd.h>
#include <linux/input.h>

namespace {
std::string deviceError(const char* action, int error)
{
    return std::string(action) + "失败，" + std::strerror(error);
}

// The faceplate KEY1 is KEY_HOME (102), not KEY_1. Only open gpio-keys.
int openBoardKeys()
{
    glob_t paths{};
    int fd = -1;
    if (::glob("/sys/class/input/event*", 0, nullptr, &paths) == 0) {
        for (size_t i = 0; i < paths.gl_pathc && fd < 0; ++i) {
            const std::string path(paths.gl_pathv[i]);
            std::ifstream file(path + "/device/name");
            std::string name;
            if (!std::getline(file, name) || name != "gpio-keys")
                continue;
            const auto node = "/dev/input" + path.substr(path.rfind('/'));
            fd = ::open(node.c_str(), O_RDONLY | O_NONBLOCK | O_CLOEXEC);
            if (fd >= 0)
                std::clog << "[KEY1] " << node << " gpio-keys KEY_HOME=102\n";
        }
    }
    ::globfree(&paths);
    return fd;
}
}
#endif

HardwareHAL::HardwareHAL(const char* mode)
{
    state_.mode = mode;
}

bool HardwareHAL::pulsePhase(bool active, std::int64_t now_ms)
{
    if (!active_ || now_ms < started_ms_)
        started_ms_ = now_ms;
    active_ = active;
    return active && ((now_ms - started_ms_) / 200) % 2 == 0;
}

MockHardwareHAL::MockHardwareHAL() : HardwareHAL("Mock 模拟") {}
MockHardwareHAL::~MockHardwareHAL() { shutdown(); }

bool MockHardwareHAL::init()
{
    if (!state_.ready)
        std::clog << "[模拟外设] 已就绪，LED1–4 熄灭，蜂鸣器静音\n";
    state_.ready = true;
    return true;
}

void MockHardwareHAL::updateAlarm(bool alarm_active, std::int64_t now_ms)
{
    if (!state_.ready)
        return;
    state_.leds_on = state_.buzzer_on = pulsePhase(alarm_active, now_ms);
}

void MockHardwareHAL::shutdown()
{
    updateAlarm(false, 0);
    if (state_.ready)
        std::clog << "[模拟外设] 已安全关断\n";
    state_.ready = false;
}

Imx6HardwareHAL::Imx6HardwareHAL() : HardwareHAL("i.MX6 实机") {}
Imx6HardwareHAL::~Imx6HardwareHAL() { shutdown(); }

bool Imx6HardwareHAL::init()
{
    if (state_.ready)
        return true;
    state_.last_error.clear();
#ifdef __linux__
    led_fd_ = ::open("/dev/ledtest", O_RDWR);
    if (led_fd_ < 0)
        state_.last_error = deviceError("打开 /dev/ledtest ", errno);
    buzzer_fd_ = ::open("/dev/input/event1", O_RDWR);
    if (buzzer_fd_ < 0)
        state_.last_error = deviceError("打开 /dev/input/event1 ", errno);

    bool ok = led_fd_ >= 0 && buzzer_fd_ >= 0;
    if (ok) {
        ok = setBuzzer(false);
        ok = setLeds(false) && ok;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    keys_fd_ = openBoardKeys();
    state_.key1_ready = keys_fd_ >= 0;
    if (!state_.key1_ready)
        std::cerr << "[KEY1] 未找到可读的 gpio-keys，请使用界面按钮消警\n";
    state_.ready = true;
    return true;
#else
    state_.last_error = "实机外设仅支持 Linux，请使用 --mock-hw";
    return false;
#endif
}

bool Imx6HardwareHAL::takeResetPress()
{
#ifdef __linux__
    bool pressed = false;
    while (keys_fd_ >= 0) {
        input_event ev{};
        const ssize_t count = ::read(keys_fd_, &ev, sizeof(ev));
        if (count < 0 && errno == EINTR)
            continue;
        if (count < 0 && (errno == EAGAIN || errno == EWOULDBLOCK))
            break;
        if (count != sizeof(ev)) {
            ::close(keys_fd_);
            keys_fd_ = -1;
            state_.key1_ready = false;
            break;
        }
        if (ev.type == EV_KEY && ev.code == KEY_HOME && ev.value == 1)
            pressed = true; // ignore release and auto-repeat
    }
    return pressed;
#else
    return false;
#endif
}

bool Imx6HardwareHAL::setLeds(bool on)
{
#ifdef __linux__
    bool ok = true;
    for (int index = 0; index < 4; ++index) {
        int result;
        do {
            result = ::ioctl(led_fd_, on ? 1UL : 0UL, index);
        } while (result < 0 && errno == EINTR);
        if (result < 0) {
            state_.last_error = deviceError("控制 /dev/ledtest ", errno);
            ok = false; // still address the remaining LEDs on shutdown
        }
    }
    if (ok)
        state_.leds_on = on;
    return ok;
#else
    (void)on;
    return false;
#endif
}

bool Imx6HardwareHAL::setBuzzer(bool on)
{
#ifdef __linux__
    struct input_event ev{};
#if defined(input_event_sec) && defined(input_event_usec)
    // Also works with 32-bit Linux headers using 64-bit time_t.
    struct timeval now{};
    ::gettimeofday(&now, nullptr);
    ev.input_event_sec = now.tv_sec;
    ev.input_event_usec = now.tv_usec;
#else
    ::gettimeofday(&ev.time, nullptr);
#endif
    ev.type = EV_SND;
    ev.code = SND_BELL;
    ev.value = on ? 1 : 0;
    ssize_t written;
    do {
        written = ::write(buzzer_fd_, &ev, sizeof(ev));
    } while (written < 0 && errno == EINTR);
    if (written != static_cast<ssize_t>(sizeof(ev))) {
        state_.last_error = deviceError("写入 /dev/input/event1 ", written < 0 ? errno : EIO);
        return false;
    }
    state_.buzzer_on = on;
    return true;
#else
    (void)on;
    return false;
#endif
}

void Imx6HardwareHAL::updateAlarm(bool alarm_active, std::int64_t now_ms)
{
    if (!state_.ready)
        return;
    const bool pulse = pulsePhase(alarm_active, now_ms);
    if ((state_.leds_on != pulse && !setLeds(pulse)) ||
        (state_.buzzer_on != pulse && !setBuzzer(pulse))) {
        // A failed write leaves hardware state uncertain. Force both outputs off.
        shutdown();
    }
}

void Imx6HardwareHAL::shutdown()
{
    state_.ready = false;
    pulsePhase(false, 0);
#ifdef __linux__
    // Never use the cached output state to skip a safety write.
    if (buzzer_fd_ >= 0)
        setBuzzer(false);
    if (led_fd_ >= 0)
        setLeds(false);
    if (keys_fd_ >= 0)
        ::close(keys_fd_);
    if (buzzer_fd_ >= 0)
        ::close(buzzer_fd_);
    if (led_fd_ >= 0)
        ::close(led_fd_);
#endif
    buzzer_fd_ = -1;
    led_fd_ = -1;
    keys_fd_ = -1;
    state_.key1_ready = false;
}
