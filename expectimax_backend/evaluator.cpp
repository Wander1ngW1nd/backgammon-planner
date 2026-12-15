#include "evaluator.hpp"

#include <algorithm>
#include <stdexcept>

#include <ATen/core/grad_mode.h>
#include <c10/core/InferenceMode.h>
#include <torch/serialize/input-archive.h>

namespace backgammon {
namespace {

std::array<float, 4> encode_count(int count) {
    return {
        count == 1 ? 1.0F : 0.0F,
        count >= 2 ? 1.0F : 0.0F,
        count >= 3 ? 1.0F : 0.0F,
        std::max(count - 3, 0) / 2.0F,
    };
}

std::int64_t read_layer_width(torch::serialize::InputArchive& layer, std::int64_t input_width,
                              const std::filesystem::path& path) {
    torch::Tensor weight;
    layer.read("weight", weight);
    if (weight.dim() != 2 || weight.size(1) != input_width || weight.size(0) <= 0) {
        throw std::invalid_argument("Incompatible evaluator weights in " + path.string());
    }
    return weight.size(0);
}

}  // namespace

Features encode(const Position& position) {
    Features features{};
    auto next = features.begin();
    const Player player = position.side_to_move;
    const int sign = player == Player::White ? 1 : -1;

    for (int relative_point = 0; relative_point < kPointCount; ++relative_point) {
        const int point = perspective_point(relative_point, player);
        const int checkers = sign * position.points[point];
        const auto own = encode_count(std::max(checkers, 0));
        const auto other = encode_count(std::max(-checkers, 0));
        next = std::copy(own.begin(), own.end(), next);
        next = std::copy(other.begin(), other.end(), next);
    }

    const int own = static_cast<int>(player);
    const int other = 1 - own;
    *next++ = position.bar[own] / 2.0F;
    *next++ = position.bar[other] / 2.0F;
    *next++ = position.borne_off[own] / static_cast<float>(kCheckerCount);
    *next = position.borne_off[other] / static_cast<float>(kCheckerCount);
    return features;
}

ValueNetwork::ValueNetwork() : ValueNetwork(256, 512, 512) {}

ValueNetwork::ValueNetwork(std::int64_t hidden_width) : ValueNetwork(hidden_width, hidden_width, 0) {}

ValueNetwork::ValueNetwork(std::int64_t first_width, std::int64_t second_width,
                           std::int64_t third_width, std::int64_t fourth_width) {
    if (first_width <= 0 || second_width <= 0 || third_width < 0 || fourth_width < 0 ||
        (fourth_width > 0 && third_width == 0)) {
        throw std::invalid_argument("Invalid hidden layer width");
    }
    hidden1_ = register_module("hidden1", torch::nn::Linear(kFeatureCount, first_width));
    hidden2_ = register_module("hidden2", torch::nn::Linear(first_width, second_width));
    if (third_width > 0) {
        hidden3_ = register_module("hidden3", torch::nn::Linear(second_width, third_width));
    }
    if (fourth_width > 0) {
        hidden4_ = register_module("hidden4", torch::nn::Linear(third_width, fourth_width));
    }
    const auto output_width = hidden4_ ? fourth_width : (hidden3_ ? third_width : second_width);
    output_ = register_module("output", torch::nn::Linear(output_width, 1));
    eval();
}

ValueNetwork ValueNetwork::from_checkpoint(const std::filesystem::path& path) {
    torch::serialize::InputArchive archive;
    archive.load_from(path.string(), torch::kCPU);

    torch::serialize::InputArchive first_layer;
    archive.read("hidden1", first_layer);
    const auto first_width = read_layer_width(first_layer, kFeatureCount, path);
    torch::serialize::InputArchive second_layer;
    archive.read("hidden2", second_layer);
    const auto second_width = read_layer_width(second_layer, first_width, path);

    torch::serialize::InputArchive third_layer;
    std::int64_t third_width = 0;
    if (archive.try_read("hidden3", third_layer)) {
        third_width = read_layer_width(third_layer, second_width, path);
    }

    torch::serialize::InputArchive fourth_layer;
    std::int64_t fourth_width = 0;
    if (archive.try_read("hidden4", fourth_layer)) {
        fourth_width = read_layer_width(fourth_layer, third_width, path);
    }
    const auto output_width = fourth_width > 0 ? fourth_width :
                             (third_width > 0 ? third_width : second_width);

    ValueNetwork network(first_width, second_width, third_width, fourth_width);
    network.load(archive);
    const auto has_dimensions = [](const torch::nn::Linear& layer, std::int64_t inputs,
                                   std::int64_t outputs) {
        return layer->weight.sizes() == at::IntArrayRef({outputs, inputs}) &&
               layer->bias.sizes() == at::IntArrayRef({outputs});
    };
    if (!has_dimensions(network.hidden1_, kFeatureCount, first_width) ||
        !has_dimensions(network.hidden2_, first_width, second_width) ||
        (network.hidden3_ && !has_dimensions(network.hidden3_, second_width, third_width)) ||
        (network.hidden4_ && !has_dimensions(network.hidden4_, third_width, fourth_width)) ||
        !has_dimensions(network.output_, output_width, 1)) {
        throw std::invalid_argument("Incompatible evaluator dimensions in " + path.string());
    }
    return network;
}

ValueNetwork ValueNetwork::widened_first_layer(std::int64_t width) const {
    const auto old_width = hidden1_->weight.size(0);
    if (width <= old_width) {
        throw std::invalid_argument("The new first hidden layer must be wider");
    }

    ValueNetwork widened(width, hidden2_->weight.size(0),
                         hidden3_ ? hidden3_->weight.size(0) : 0,
                         hidden4_ ? hidden4_->weight.size(0) : 0);
    widened.to(hidden1_->weight.device(), hidden1_->weight.scalar_type());
    const at::NoGradGuard no_grad;
    widened.hidden1_->weight.narrow(0, 0, old_width).copy_(hidden1_->weight);
    widened.hidden1_->bias.narrow(0, 0, old_width).copy_(hidden1_->bias);
    // The added activations contribute zero to the second layer at startup.
    widened.hidden2_->weight.narrow(1, 0, old_width).copy_(hidden2_->weight);
    widened.hidden2_->weight.narrow(1, old_width, width - old_width).zero_();
    widened.hidden2_->bias.copy_(hidden2_->bias);

    const auto copy_layer = [](torch::nn::Linear& target, const torch::nn::Linear& source) {
        target->weight.copy_(source->weight);
        target->bias.copy_(source->bias);
    };
    if (hidden3_) {
        copy_layer(widened.hidden3_, hidden3_);
    }
    if (hidden4_) {
        copy_layer(widened.hidden4_, hidden4_);
    }
    copy_layer(widened.output_, output_);
    return widened;
}

torch::Tensor ValueNetwork::forward(const torch::Tensor& features) {
    const auto first = torch::relu(hidden1_->forward(features));
    const auto second = torch::relu(hidden2_->forward(first));
    const auto third = hidden3_ ? torch::relu(hidden3_->forward(second)) : second;
    const auto last = hidden4_ ? torch::relu(hidden4_->forward(third)) : third;
    return output_->forward(last);
}

std::vector<float> ValueNetwork::evaluate_batch(std::span<const Features> batch) {
    if (batch.empty()) {
        return {};
    }

    const c10::InferenceMode inference;
    const auto size = static_cast<std::int64_t>(batch.size());
    const auto input = torch::empty({size, kFeatureCount}, torch::kFloat32);
    auto* next = input.data_ptr<float>();
    for (const auto& features : batch) {
        next = std::copy(features.begin(), features.end(), next);
    }
    const auto output = forward(input.to(hidden1_->weight.options())).to(torch::kCPU, torch::kFloat32);
    const auto* values = output.data_ptr<float>();
    return {values, values + size};
}

float ValueNetwork::evaluate(const Position& position) {
    const auto features = encode(position);
    return evaluate_batch(std::span(&features, 1)).front();
}

}  // namespace backgammon
