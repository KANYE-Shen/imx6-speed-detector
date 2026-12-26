#include "hardware_hal.hpp"
#include "speed_tracker.hpp"

#include <cmath>
#include <iostream>
#include <stdexcept>

namespace {
void check(bool ok, const char* message)
{
    if (!ok)
        throw std::runtime_error(message);
}

DetectionResult target(float x)
{
    DetectionResult result;
    result.has_target = true;
    result.class_id = 1;
    result.center_px = {x, 100.f};
    return result;
}
}

int main()
{
    try {
        SpeedTracker tracker;
        MockHardwareHAL hal;
        check(hal.init(), "HAL init");
        tracker.update(0, target(100));
        check(!tracker.state().alarm_latched, "first point must not alert");
        // 89.143 px in 50 ms, with the default alpha and scale -> 31.2 cm/s.
        auto peak = tracker.update(.05, target(189.143f));
        hal.updateAlarm(peak.alarm_latched, 100);
        std::cout << "threshold=" << tracker.settings().alarm_threshold_cm_s
                  << " peak=" << peak.max_speed_cm_s
                  << " latched=" << peak.alarm_latched
                  << " buzzer=" << hal.state().buzzer_on << std::endl;
        check(std::abs(peak.max_speed_cm_s - 31.2) < .01, "peak value");
        check(peak.alarm_latched && hal.state().leds_on && hal.state().buzzer_on,
              "one filtered crossing must start both outputs");
        tracker.update(.2, target(189.143f));
        tracker.update(.3, DetectionResult{});
        check(tracker.state().alarm_latched && !tracker.state().alarm_instant, "lost target must not clear alarm");
        hal.updateAlarm(true, 300);
        check(!hal.state().leds_on && !hal.state().buzzer_on, "pulse gap");
        hal.updateAlarm(true, 500);
        check(hal.state().leds_on && hal.state().buzzer_on, "next pulse");
        tracker.resetMaxAndClearAlarm();
        hal.updateAlarm(tracker.state().alarm_latched, 510);
        check(!hal.state().leds_on && !hal.state().buzzer_on &&
              tracker.state().max_speed_cm_s == 0, "reset during pulse");
        auto settings = tracker.settings();
        settings.confirm_frames = 3;
        settings.ema_alpha = 1.;
        SpeedTracker delayed(settings);
        delayed.update(0, target(0));
        delayed.update(.1, target(70));
        check(!delayed.update(.2, target(140)).alarm_latched, "explicit 3-frame confirmation");
        check(delayed.update(.3, target(210)).alarm_latched, "third crossing must alarm");
        settings.confirm_frames = 1;
        SpeedTracker boundary(settings);
        boundary.update(0, target(0));
        check(!boundary.update(.125, target(74)).alarm_latched, "below limit");
        check(boundary.update(.25, target(149)).alarm_latched, "inclusive boundary");
        boundary.resetMaxAndClearAlarm();
        check(!boundary.update(.375, target(230)).alarm_latched, "same crossing must stay acknowledged");
        check(!boundary.update(.5, target(230)).alarm_latched, "slowdown must rearm without alarming");
        check(boundary.update(.625, target(312)).alarm_latched, "a new crossing must alarm again");
        std::cout << "PASS: peak, latch, synchronized outputs, reset, confirmation, boundary, rearm\n";
    } catch (const std::exception& ex) {
        std::cerr << "FAIL: " << ex.what() << '\n';
        return 1;
    }
}
