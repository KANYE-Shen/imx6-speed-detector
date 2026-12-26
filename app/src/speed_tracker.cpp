#include "speed_tracker.hpp"

#include <algorithm>
#include <cmath>

SpeedTracker::SpeedTracker(const TrackerSettings& settings)
{
    setSettings(settings);
}

void SpeedTracker::setSettings(TrackerSettings settings)
{
    settings.px_per_cm = std::max(0.1, settings.px_per_cm);
    settings.alarm_threshold_cm_s = std::max(0.0, settings.alarm_threshold_cm_s);
    settings.window_sec = std::max(0.001, settings.window_sec);
    settings.deadzone_px_s = std::max(0.0, settings.deadzone_px_s);
    settings.ema_alpha = std::clamp(settings.ema_alpha, 0.0, 1.0);
    settings.confirm_frames = std::max(1, settings.confirm_frames);
    settings.max_lost_frames = std::max(1, settings.max_lost_frames);

    if (settings.filter_enabled != settings_.filter_enabled ||
        settings.window_sec != settings_.window_sec ||
        settings.deadzone_px_s != settings_.deadzone_px_s ||
        settings.ema_alpha != settings_.ema_alpha) {
        resetMotion();
    }
    if (settings.px_per_cm != settings_.px_per_cm ||
        settings.alarm_threshold_cm_s != settings_.alarm_threshold_cm_s ||
        settings.confirm_frames != settings_.confirm_frames) {
        over_thresh_streak_ = 0;
        state_.alarm_instant = false;
    }
    settings_ = settings;
    state_.speed_cm_s = state_.speed_px_s / settings_.px_per_cm;
    state_.max_speed_cm_s = state_.max_speed_px_s / settings_.px_per_cm;
}

void SpeedTracker::resetMotion()
{
    trajectory_.clear();
    window_.clear();
    lost_frames_ = stationary_frames_ = over_thresh_streak_ = 0;
    wait_for_slowdown_ = false;
    ema_px_s_ = 0.0;
    state_.speed_px_s = state_.speed_cm_s = 0.0;
    state_.alarm_instant = false;
}

void SpeedTracker::clearAlarm()
{
    // Acknowledge this crossing, not the next one.
    if (state_.alarm_latched && state_.speed_cm_s >= settings_.alarm_threshold_cm_s)
        wait_for_slowdown_ = true;
    over_thresh_streak_ = 0;
    state_.alarm_instant = state_.alarm_latched = false;
}

void SpeedTracker::resetMaxAndClearAlarm()
{
    state_.max_speed_px_s = state_.max_speed_cm_s = 0.0;
    clearAlarm();
}

const SpeedState& SpeedTracker::update(double timestamp_sec, const DetectionResult& detection)
{
    if (!std::isfinite(timestamp_sec)) {
        resetMotion();
        return state_;
    }
    if (!trajectory_.empty()) {
        const auto& last = trajectory_.back();
        const double gap = timestamp_sec - last.timestamp_sec;
        if (gap < 0.0 || gap > 0.5 ||
            (detection.has_target && last.class_id != detection.class_id))
            resetMotion();
    }

    if (!detection.has_target || !std::isfinite(detection.center_px.x) ||
        !std::isfinite(detection.center_px.y)) {
        over_thresh_streak_ = 0;
        state_.alarm_instant = false;
        ++lost_frames_;
        if (trajectory_.empty() || lost_frames_ >= settings_.max_lost_frames)
            resetMotion();
        return state_;
    }

    lost_frames_ = 0;
    const TrackPoint current{timestamp_sec, detection.center_px, detection.class_id};
    const bool filtered = settings_.filter_enabled;
    if (!trajectory_.empty() && timestamp_sec == trajectory_.back().timestamp_sec)
        return state_;

    trajectory_.push_back(current);
    if (trajectory_.size() > 32)
        trajectory_.pop_front();
    if (filtered) {
        window_.push_back(current);
        while (window_.size() > 1 &&
               timestamp_sec - window_.front().timestamp_sec > settings_.window_sec)
            window_.pop_front();
    }
    if (trajectory_.size() < 2)
        return state_;

    const TrackPoint& previous = trajectory_[trajectory_.size() - 2];
    const TrackPoint* start = &previous;
    if (filtered && window_.size() > 1) {
        // The oldest in-window point maximizes dt. During warm-up accept a
        // shorter baseline. At low frame rates fall back to the previous frame.
        const auto baseline = std::find_if(window_.begin(), window_.end(),
            [timestamp_sec](const TrackPoint& p) {
                return timestamp_sec - p.timestamp_sec >= 0.04;
            });
        start = baseline != window_.end() ? &*baseline : &window_.front();
    }
    const double dt = timestamp_sec - start->timestamp_sec;
    if (dt <= 0.0 || (filtered && dt < 0.001))
        return state_;
    const double dx = static_cast<double>(current.center_px.x) - start->center_px.x;
    const double dy = static_cast<double>(current.center_px.y) - start->center_px.y;
    const double raw_px_s = std::hypot(dx, dy) / dt;
    if (!std::isfinite(raw_px_s)) {
        resetMotion();
        return state_;
    }

    if (filtered) {
        const double deadzoned = raw_px_s < settings_.deadzone_px_s ? 0.0 : raw_px_s;
        stationary_frames_ = deadzoned == 0.0 ? std::min(3, stationary_frames_ + 1) : 0;
        const double alpha = settings_.ema_alpha;
        ema_px_s_ = alpha * deadzoned + (1.0 - alpha) * ema_px_s_;
        if (stationary_frames_ >= 3)
            ema_px_s_ = 0.0;
        state_.speed_px_s = ema_px_s_;
    } else {
        state_.speed_px_s = raw_px_s;
    }

    state_.speed_cm_s = state_.speed_px_s / settings_.px_per_cm;
    state_.max_speed_px_s = std::max(state_.max_speed_px_s, state_.speed_px_s);
    state_.max_speed_cm_s = std::max(state_.max_speed_cm_s, state_.speed_cm_s);
    const int required = filtered ? settings_.confirm_frames : 1;
    if (state_.speed_cm_s < settings_.alarm_threshold_cm_s) {
        wait_for_slowdown_ = false;
        over_thresh_streak_ = 0;
    } else if (!wait_for_slowdown_) {
        if (over_thresh_streak_ < required)
            ++over_thresh_streak_;
    }
    state_.alarm_instant = over_thresh_streak_ >= required;
    if (state_.alarm_instant)
        state_.alarm_latched = true;
    return state_;
}
