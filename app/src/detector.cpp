#include "detector.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <fstream>
#include <utility>

#if __has_include(<ncnn/net.h>)
#include <ncnn/net.h>
#else
#include <net.h>
#endif
#include <opencv2/imgproc.hpp>

namespace {
std::vector<std::string> readLabels(const std::string& path)
{
    std::ifstream file(path, std::ios::binary);
    std::vector<std::string> names;
    std::string line;
    while (std::getline(file, line)) {
        if (names.empty() && line.compare(0, 3, "\xEF\xBB\xBF") == 0)
            line.erase(0, 3);
        const auto first = line.find_first_not_of(" \t\r");
        if (first != std::string::npos)
            names.push_back(line.substr(first, line.find_last_not_of(" \t\r") - first + 1));
    }
    if (names.empty())
        return {"背景", "水杯", "水瓶", "手机", "鼠标"};
    return names;
}

bool nonemptyFile(const std::string& path)
{
    std::ifstream file(path, std::ios::binary | std::ios::ate);
    return file && file.tellg() > 0;
}

// Flatten padded channel planes using ncnn's reshape, never reading cstep padding.
ncnn::Mat flatVector(const ncnn::Mat& output)
{
    if (output.empty() || output.elemsize != sizeof(float) || output.elempack != 1 ||
        output.dims < 1 || output.dims > 3)
        return {};
    return output.reshape(output.w * output.h * output.c);
}

bool extractHead(ncnn::Extractor& ex, const char*& name, const char* alternate, ncnn::Mat& out)
{
    if (ex.extract(name, out) == 0 && !out.empty())
        return true;
    name = alternate;
    return ex.extract(name, out) == 0 && !out.empty();
}
}

struct Detector::Model {
    ncnn::Net net;
    const char* input = "input";
    const char* classes = "cls_logits";
    const char* boxes = "bbox_pred";
};

Detector::Detector() = default;
Detector::~Detector() = default;

bool Detector::load(const std::string& param_path, const std::string& bin_path,
                    const std::string& labels_path, int threads, float conf_threshold)
{
    loaded_ = false;
    model_.reset();
    error_.clear();
    labels_ = readLabels(labels_path);
    conf_threshold_ = std::clamp(conf_threshold, 0.0f, 1.0f);
    if (!nonemptyFile(param_path) || !nonemptyFile(bin_path)) {
        error_ = "模型文件缺失、不可读或为空";
        return false;
    }
    try {
        auto model = std::make_unique<Model>();
        model->net.opt.num_threads = std::max(1, threads);
        if (model->net.load_param(param_path.c_str()) != 0) {
            error_ = "ncnn 无法读取模型结构";
            return false;
        }
        if (model->net.load_model(bin_path.c_str()) != 0) {
            error_ = "ncnn 无法读取模型权重";
            return false;
        }
        model_ = std::move(model);
        loaded_ = true;
    } catch (const std::exception& e) {
        error_ = std::string("模型加载异常，") + e.what();
    }
    return loaded_;
}

std::string Detector::label(int class_id) const
{
    if (class_id >= 0 && static_cast<std::size_t>(class_id) < labels_.size())
        return labels_[class_id];
    return "类别 " + std::to_string(class_id);
}

DetectionResult Detector::detect(const cv::Mat& frame)
{
    DetectionResult result;
    if (!loaded_ || frame.empty() || frame.depth() != CV_8U)
        return result;

    try {
        cv::Mat bgr;
        switch (frame.channels()) {
        case 1: cv::cvtColor(frame, bgr, cv::COLOR_GRAY2BGR); break;
        case 3: bgr = frame; break;
        case 4: cv::cvtColor(frame, bgr, cv::COLOR_BGRA2BGR); break;
        default: return result;
        }
        if (!bgr.isContinuous())
            bgr = bgr.clone();
        ncnn::Mat in = ncnn::Mat::from_pixels_resize(
            bgr.data, ncnn::Mat::PIXEL_BGR2RGB, bgr.cols, bgr.rows, 192, 192);
        if (in.empty())
            return result;
        const float mean_vals[3] = {123.675f, 116.28f, 103.53f};
        const float norm_vals[3] = {1.0f / (0.229f * 255.0f), 1.0f / (0.224f * 255.0f),
                                    1.0f / (0.225f * 255.0f)};
        in.substract_mean_normalize(mean_vals, norm_vals);

        auto& model = *model_;
        const auto start = std::chrono::steady_clock::now();
        auto ex = model.net.create_extractor();
        if (ex.input(model.input, in) != 0) {
            model.input = "in0";
            if (ex.input(model.input, in) != 0) {
                loaded_ = false;
                error_ = "找不到输入 input 或 in0";
                return result;
            }
        }
        ncnn::Mat cls, box;
        if (!extractHead(ex, model.classes, "out0", cls) ||
            !extractHead(ex, model.boxes, "out1", box)) {
            loaded_ = false;
            error_ = "分类或边框输出读取失败";
            return result;
        }
        result.infer_ms = std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - start).count();
        const ncnn::Mat logits = flatVector(cls);
        const ncnn::Mat coords = flatVector(box);
        if (logits.empty() || logits.w < 2 || coords.empty() || coords.w != 4) {
            loaded_ = false;
            error_ = "分类或边框输出维度错误";
            return result;
        }

        const float* values = logits;
        const float* bounds = coords;
        for (int i = 0; i < logits.w; ++i)
            if (!std::isfinite(values[i]))
                return result;
        for (int i = 0; i < 4; ++i)
            if (!std::isfinite(bounds[i]))
                return result;

        const float* best = std::max_element(values, values + logits.w);
        const double max_logit = *best;
        double sum = 0.0;
        double foreground = 0.0;
        for (int i = 0; i < logits.w; ++i) {
            const double weight = std::exp(values[i] - max_logit);
            sum += weight;
            if (i > 0)
                foreground = std::max(foreground, weight);
        }
        result.class_id = static_cast<int>(best - values);
        result.confidence = static_cast<float>(1.0 / sum);
        result.background_probability = static_cast<float>(std::exp(values[0] - max_logit) / sum);
        result.foreground_probability = static_cast<float>(foreground / sum);
        if (result.class_id == 0 || result.confidence < conf_threshold_)
            return result;

        const auto unit = [](float x) { return std::clamp(x, 0.0f, 1.0f); };
        const float cx = unit(bounds[0]), cy = unit(bounds[1]);
        const float w = unit(bounds[2]), h = unit(bounds[3]);
        const float x1 = unit(cx - w * 0.5f), y1 = unit(cy - h * 0.5f);
        const float x2 = unit(cx + w * 0.5f), y2 = unit(cy + h * 0.5f);
        result.center_px = cv::Point2f(cx * bgr.cols, cy * bgr.rows);
        result.bbox_px = cv::Rect2f(x1 * bgr.cols, y1 * bgr.rows,
                                    (x2 - x1) * bgr.cols, (y2 - y1) * bgr.rows);
        result.has_target = true;
    } catch (const std::exception& e) {
        loaded_ = false;
        error_ = std::string("推理异常，") + e.what();
    }
    return result;
}
