#include "live_tracker.hpp"

#include <opencv2/imgproc.hpp>
#include <algorithm>
#include <cmath>

namespace {
// Track a central, textured patch in a small search area. Reject a flat patch
// or an uncertain match rather than inventing motion when the target is lost.
bool follow(DetectionResult& obj, const cv::Mat& before, const cv::Mat& after,
            const cv::Size& source)
{
    if (!obj.has_target || before.size() != after.size())
        return false;
    const float sx = float(before.cols) / source.width;
    const float sy = float(before.rows) / source.height;
    const auto& box = obj.bbox_px;
    const int w = std::clamp(cvRound(box.width * sx * .88), 18, 84);
    const int h = std::clamp(cvRound(box.height * sy * .88), 18, 76);
    const cv::Rect screen(0, 0, before.cols, before.rows);
    const cv::Rect roi = cv::Rect(cvRound(obj.center_px.x * sx) - w/2,
                                  cvRound(obj.center_px.y * sy) - h/2, w, h) & screen;
    if (roi.width < 15 || roi.height < 15)
        return false;
    cv::Scalar mean, sigma;
    cv::meanStdDev(before(roi), mean, sigma);
    if (sigma[0] < 4.0)
        return false;
    const int margin = 23;
    const cv::Rect search = cv::Rect(roi.x-margin, roi.y-margin,
        roi.width + margin*2, roi.height + margin*2) & screen;
    cv::Mat scores;
    cv::matchTemplate(after(search), before(roi), scores, cv::TM_CCOEFF_NORMED);
    cv::Point at;
    double quality;
    cv::minMaxLoc(scores, nullptr, &quality, nullptr, &at);
    if (!std::isfinite(quality) || quality < .62)
        return false;
    const float dx = (search.x + at.x - roi.x) / sx;
    const float dy = (search.y + at.y - roi.y) / sy;
    obj.center_px += cv::Point2f(dx, dy);
    obj.bbox_px.x += dx;
    obj.bbox_px.y += dy;
    return obj.center_px.x >= 0 && obj.center_px.y >= 0 &&
        obj.center_px.x < source.width && obj.center_px.y < source.height;
}
}

LiveTracker::LiveTracker(Detector& d)
    : network_(d), loaded_(d.isLoaded()), error_(d.lastError()) {}

DetectionResult LiveTracker::step(const cv::Mat& bgr, double time, bool& discontinuity)
{
    if (!loaded_)
        return {};
    cv::Mat small, gray;
    cv::resize(bgr, small, cv::Size(176,132), 0, 0, cv::INTER_LINEAR);
    cv::cvtColor(small, gray, cv::COLOR_BGR2GRAY);
    if (discontinuity || time - last_time_ > .5 || history_.size() >= 60) {
        history_.clear();
        object_ = {};
        discard_ = inference_.valid();
        discontinuity = true;
    }
    last_time_ = time;
    if (object_.has_target && !history_.empty() &&
        !follow(object_, history_.back(), gray, bgr.size())) {
        object_ = {};
        discontinuity = true;
    }
    history_.push_back(gray);
    if (inference_.valid() &&
        inference_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) {
        auto next = inference_.get();
        loaded_ = network_.isLoaded();
        error_ = network_.lastError();
        last_ms_ = next.infer_ms;
        if (discard_ || !next.has_target) {
            object_ = {};
        } else if (object_.has_target && next.class_id == object_.class_id &&
                   cv::norm(snapshot_center_ - next.center_px) < .35 * bgr.cols) {
            // Keep the measured center. Box-regression jitter is not velocity.
            object_.confidence = next.confidence;
        } else {
            // The prediction is for the snapshot, not for the current frame.
            // Bring a new box up to date before showing it or measuring speed.
            for (std::size_t i = 1; i < history_.size(); ++i) {
                if (!follow(next, history_[i-1], history_[i], bgr.size())) {
                    next = {};
                    break;
                }
            }
            object_ = next;
            discontinuity = true;
        }
    }
    if (!inference_.valid() && loaded_) {
        history_.clear();
        history_.push_back(gray);
        discard_ = false;
        snapshot_center_ = object_.center_px;
        inference_ = std::async(std::launch::async,
            [this, frame = bgr.clone()] { return network_.detect(frame); });
    }
    object_.infer_ms = last_ms_;
    return object_;
}
