#pragma once

#include <cstdint>
#include <string>

struct HardwareState {
    std::string mode;
    bool ready = false;
    bool leds_on = false;
    bool buzzer_on = false;
    bool key1_ready = false;
    std::string last_error;
};

// All HAL operations run on the GUI thread, including signal-driven shutdown.
class HardwareHAL {
public:
    virtual ~HardwareHAL() = default;
    virtual bool init() = 0;
    virtual void updateAlarm(bool alarm_active, std::int64_t now_ms) = 0;
    virtual bool takeResetPress() { return false; }
    virtual void shutdown() = 0;
    virtual HardwareState state() const = 0;

    HardwareHAL(const HardwareHAL&) = delete;
    HardwareHAL& operator=(const HardwareHAL&) = delete;

protected:
    explicit HardwareHAL(const char* mode);
    bool pulsePhase(bool active, std::int64_t now_ms);
    HardwareState state_;

private:
    bool active_ = false;
    std::int64_t started_ms_ = 0;
};

class MockHardwareHAL final : public HardwareHAL {
public:
    MockHardwareHAL();
    ~MockHardwareHAL() override;
    bool init() override;
    void updateAlarm(bool alarm_active, std::int64_t now_ms) override;
    void shutdown() override;
    HardwareState state() const override { return state_; }
};

class Imx6HardwareHAL final : public HardwareHAL {
public:
    Imx6HardwareHAL();
    ~Imx6HardwareHAL() override;
    bool init() override;
    void updateAlarm(bool alarm_active, std::int64_t now_ms) override;
    bool takeResetPress() override;
    void shutdown() override;
    HardwareState state() const override { return state_; }

private:
    bool setLeds(bool on);
    bool setBuzzer(bool on);
    int led_fd_ = -1;
    int buzzer_fd_ = -1;
    int keys_fd_ = -1;
};
