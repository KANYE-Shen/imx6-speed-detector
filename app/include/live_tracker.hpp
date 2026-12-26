#pragma once

#include "detector.hpp"

#include <deque>
#include <future>

// The camera does not wait for the classifier. Between two ncnn results the
// motion of the detected patch is measured in the actual intervening frames.
class LiveTracker final {
public:
    explicit LiveTracker(Detector& network);
    DetectionResult step(const cv::Mat& bgr, double time, bool& discontinuity);
    bool ready() const { return loaded_; }
    const std::string& error() const { return error_; }

private:
    Detector& network_;
    bool loaded_;
    std::string error_;
    std::future<DetectionResult> inference_;
    DetectionResult object_;
    cv::Point2f snapshot_center_;
    std::deque<cv::Mat> history_;
    double last_time_ = -1;
    double last_ms_ = 0;
    bool discard_ = false;
};
