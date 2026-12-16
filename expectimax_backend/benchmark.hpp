#pragma once
#include "search.hpp"
#include <map>
#include <string>

namespace backgammon {
struct RunResult {
    int index = 0;
    double score = 0;
    std::map<std::string, long long> counts;
};
struct Weights {
    std::vector<std::vector<float>> layers;
    std::function<float(float)> tanh32;
};
RunResult benchmark(const Position &root, Dice dice, const std::vector<Position> &options,
                    std::string method, std::string kind, int depth, int budget,
                    const std::vector<unsigned> &rng, bool merge, int turns, const Weights &weights,
                    const LeafBatch &network);
} // namespace backgammon
