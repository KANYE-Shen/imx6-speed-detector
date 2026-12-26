#pragma once

#include "detector.hpp"

#include <deque>

struct TrackerSettings {
    double px_per_cm = 20.0;
    double alarm_threshold_cm_s = 30.0;
    double window_sec = 0.12;
    double deadzone_px_s = 15.0;
    double ema_alpha = 0.35;
    int confirm_frames = 1;
    int max_lost_frames = 5;
    bool filter_enabled = true;
};

struct TrackPoint {
    double timestamp_sec;
    cv::Point2f center_px;
    int class_id;
};

struct SpeedState {
    double speed_px_s = 0.0;
    double speed_cm_s = 0.0;
    double max_speed_px_s = 0.0;
    double max_speed_cm_s = 0.0;
    bool alarm_instant = false;
    bool alarm_latched = false;
};

class SpeedTracker {
public:
    explicit SpeedTracker(const TrackerSettings& settings = {});
    void setSettings(TrackerSettings settings);
    const TrackerSettings& settings() const { return settings_; }
    const SpeedState& update(double timestamp_sec, const DetectionResult& detection);
    const SpeedState& state() const { return state_; }
    const std::deque<TrackPoint>& trajectory() const { return trajectory_; }

    // Discontinuities never acknowledge an alarm or erase a recorded peak.
    void resetMotion();
    void resetMaxAndClearAlarm();
    void clearAlarm();

private:
    TrackerSettings settings_;
    SpeedState state_;
    std::deque<TrackPoint> trajectory_;
    std::deque<TrackPoint> window_;
    double ema_px_s_ = 0.0;
    int lost_frames_ = 0;
    int stationary_frames_ = 0;
    int over_thresh_streak_ = 0;
    bool wait_for_slowdown_ = false;
};
