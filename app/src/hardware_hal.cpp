#include "hardware_hal.hpp"

#include <iostream>

#ifdef __linux__
#include <cerrno>
#include <cstring>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <sys/time.h>
#include <unistd.h>
#include <linux/input.h>

namespace {
std::string deviceError(const char* action, int error)
{
    return std::string(action) + "失败，" + std::strerror(error);
}
}
#endif

HardwareHAL::HardwareHAL(const char* mode)
{
    state_.mode = mode;
}

bool HardwareHAL::buzzerPhase(bool active, std::int64_t now_ms)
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
        std::clog << "[模拟外设] 已就绪，LED1 熄灭，蜂鸣器静音\n";
    state_.ready = true;
    return true;
}

void MockHardwareHAL::updateAlarm(bool alarm_active, std::int64_t now_ms)
{
    if (!state_.ready)
        return;
    // Log transitions of the alarm only. The panel shows every pulse.
    if (state_.led1_on != alarm_active) {
        std::clog << (alarm_active
            ? "[模拟外设] 超速，LED1 常亮，蜂鸣器每 200 ms 切换\n"
            : "[模拟外设] 报警解除，LED1 熄灭，蜂鸣器静音\n");
    }
    state_.led1_on = alarm_active;
    state_.buzzer_on = buzzerPhase(alarm_active, now_ms);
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
        for (int idx = 0; idx < 4; ++idx)
            ok = setLed(idx, false) && ok;
    }
    if (!ok) {
        shutdown();
        return false;
    }
    state_.ready = true;
    return true;
#else
    state_.last_error = "实机外设仅支持 Linux，请使用 --mock-hw";
    return false;
#endif
}

bool Imx6HardwareHAL::setLed(int index, bool on)
{
#ifdef __linux__
    int result;
    do {
        result = ::ioctl(led_fd_, on ? 1UL : 0UL, index);
    } while (result < 0 && errno == EINTR);
    if (result < 0) {
        state_.last_error = deviceError("控制 /dev/ledtest ", errno);
        return false;
    }
    if (index == 0)
        state_.led1_on = on;
    return true;
#else
    (void)index;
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
    const bool buzz = buzzerPhase(alarm_active, now_ms);
    if ((state_.led1_on != alarm_active && !setLed(0, alarm_active)) ||
        (state_.buzzer_on != buzz && !setBuzzer(buzz))) {
        // A failed write leaves hardware state uncertain. Force both outputs off.
        shutdown();
    }
}

void Imx6HardwareHAL::shutdown()
{
    state_.ready = false;
    buzzerPhase(false, 0);
#ifdef __linux__
    // Never use the cached output state to skip a safety write.
    if (buzzer_fd_ >= 0)
        setBuzzer(false);
    if (led_fd_ >= 0) {
        for (int idx = 0; idx < 4; ++idx)
            setLed(idx, false);
    }
    if (buzzer_fd_ >= 0)
        ::close(buzzer_fd_);
    if (led_fd_ >= 0)
        ::close(led_fd_);
#endif
    buzzer_fd_ = -1;
    led_fd_ = -1;
}
