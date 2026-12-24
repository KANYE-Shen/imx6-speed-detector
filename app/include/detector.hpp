#pragma once

#include <memory>
#include <string>
#include <vector>

#include <opencv2/core.hpp>

struct DetectionResult {
    bool has_target = false;
    int class_id = 0;
    float confidence = 0.0f;
    float background_probability = 0.0f;
    float foreground_probability = 0.0f;
    cv::Rect2f bbox_px{};
    cv::Point2f center_px{};
    double infer_ms = 0.0;
};

class Detector {
public:
    Detector();
    ~Detector();
    Detector(const Detector&) = delete;
    Detector& operator=(const Detector&) = delete;

    bool load(const std::string& param_path, const std::string& bin_path,
              const std::string& labels_path, int threads = 2, float conf_threshold = 0.45f);
    bool isLoaded() const { return loaded_; }
    const std::string& lastError() const { return error_; }
    std::string label(int class_id) const;
    DetectionResult detect(const cv::Mat& frame);

private:
    struct Model;
    std::unique_ptr<Model> model_;
    std::vector<std::string> labels_;
    std::string error_;
    float conf_threshold_ = 0.45f;
    bool loaded_ = false;
};
