#pragma once

#include "position.hpp"

#include <filesystem>
#include <span>

#include <torch/nn/modules/linear.h>
#include <torch/types.h>

namespace backgammon {

inline constexpr int kFeatureCount = 196;
using Features = std::array<float, kFeatureCount>;

Features encode(const Position& position);

class ValueNetwork final : public torch::nn::Module {
public:
    ValueNetwork();
    explicit ValueNetwork(std::int64_t hidden_width);
    static ValueNetwork from_checkpoint(const std::filesystem::path& path);
    ValueNetwork widened_first_layer(std::int64_t width) const;

    torch::Tensor forward(const torch::Tensor& features);
    std::vector<float> evaluate_batch(std::span<const Features> batch);
    // Evaluates a nonterminal position from the viewpoint of side_to_move.
    float evaluate(const Position& position);

private:
    ValueNetwork(std::int64_t first_width, std::int64_t second_width, std::int64_t third_width,
                 std::int64_t fourth_width = 0);

    torch::nn::Linear hidden1_{nullptr};
    torch::nn::Linear hidden2_{nullptr};
    torch::nn::Linear hidden3_{nullptr};
    torch::nn::Linear hidden4_{nullptr};
    torch::nn::Linear output_{nullptr};
};

}  // namespace backgammon
