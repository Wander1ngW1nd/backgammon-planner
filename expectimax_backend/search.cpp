#include "search.hpp"

#include "evaluator.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <span>
#include <stdexcept>
#include <unordered_map>

namespace backgammon {
namespace {

constexpr int kDieSides = 6;
constexpr int kRollCount = kDieSides * (kDieSides + 1) / 2;
constexpr int kOrderedRollCount = kDieSides * kDieSides;
constexpr std::size_t kMaxCachedPositions = 262144;
constexpr std::size_t kInferenceBatchSize = 512;

struct PositionHash {
    std::size_t operator()(const Position& position) const {
        std::uint64_t hash = 14695981039346656037ULL;
        const auto add = [&hash](std::uint8_t value) {
            hash ^= value;
            hash *= 1099511628211ULL;
        };
        for (auto point : position.points) {
            add(static_cast<std::uint8_t>(point));
        }
        for (auto count : position.bar) {
            add(count);
        }
        for (auto count : position.borne_off) {
            add(count);
        }
        add(static_cast<std::uint8_t>(position.side_to_move));
        return static_cast<std::size_t>(hash);
    }
};

struct SearchKey {
    Position position;
    int depth;

    bool operator==(const SearchKey&) const = default;
};

struct SearchKeyHash {
    std::size_t operator()(const SearchKey& key) const {
        return PositionHash{}(key.position) * 31 + static_cast<std::size_t>(key.depth);
    }
};

class Search {
public:
    explicit Search(ValueNetwork& network) : network_(&network) {}
    explicit Search(const LeafBatch& evaluate) : custom_(&evaluate) {}

    std::vector<double> evaluate_positions(std::span<const Position> positions, int depth) {
        if (depth == 0) {
            return evaluate_leaves(positions);
        }

        std::vector<double> scores;
        scores.reserve(positions.size());
        for (const auto& position : positions) {
            scores.push_back(evaluate_position(position, depth));
        }
        return scores;
    }

private:
    std::vector<double> evaluate_leaves(std::span<const Position> positions) {
        if (leaf_cache_.size() >= kMaxCachedPositions) {
            leaf_cache_.clear();
        }

        std::vector<double> scores(positions.size());
        std::vector<float*> cached_scores(positions.size(), nullptr);
        std::vector<float*> new_scores;
        std::vector<Features> batch;
        std::vector<Position> custom_batch;
        for (std::size_t index = 0; index < positions.size(); ++index) {
            const auto& position = positions[index];
            if (const auto reward = terminal_reward(position, position.side_to_move)) {
                scores[index] = custom_ ? std::clamp(*reward, -1, 1) : *reward;
                continue;
            }
            const auto [cached, inserted] = leaf_cache_.try_emplace(position, 0.0F);
            cached_scores[index] = &cached->second;
            if (inserted) {
                new_scores.push_back(&cached->second);
                if (custom_) custom_batch.push_back(position);
                else batch.push_back(encode(position));
            }
        }

        const std::span<const Features> inputs(batch);
        for (std::size_t start = 0; start < new_scores.size(); start += kInferenceBatchSize) {
            const auto count = std::min(kInferenceBatchSize, new_scores.size() - start);
            const auto values = custom_
                ? (*custom_)(std::span<const Position>(custom_batch).subspan(start, count))
                : network_->evaluate_batch(inputs.subspan(start, count));
            if (values.size() != count) throw std::runtime_error("Wrong leaf batch size");
            for (std::size_t index = 0; index < values.size(); ++index) {
                if (!std::isfinite(values[index])) {
                    throw std::runtime_error("The evaluator returned a non-finite value");
                }
                *new_scores[start + index] = values[index];
            }
        }
        for (std::size_t index = 0; index < scores.size(); ++index) {
            if (cached_scores[index]) {
                scores[index] = *cached_scores[index];
            }
        }
        return scores;
    }

    double evaluate_position(const Position& position, int depth) {
        if (const auto reward = terminal_reward(position, position.side_to_move)) {
            return custom_ ? std::clamp(*reward, -1, 1) : *reward;
        }

        const SearchKey key{position, depth};
        if (const auto cached = search_cache_.find(key); cached != search_cache_.end()) {
            return cached->second;
        }

        struct Roll {
            std::size_t end;
            int multiplicity;
        };

        std::vector<Position> successors;
        std::array<Roll, kRollCount> rolls;
        auto roll = rolls.begin();
        for (int first = 1; first <= kDieSides; ++first) {
            for (int second = first; second <= kDieSides; ++second) {
                for (const auto& turn : legal_turns(position, {first, second})) {
                    successors.push_back(turn.position);
                }
                *roll++ = {successors.size(), first == second ? 1 : 2};
            }
        }

        const auto scores = evaluate_positions(successors, depth - 1);
        double weighted_sum = 0.0;
        auto first_score = scores.begin();
        for (const auto& outcome : rolls) {
            const auto next_roll = scores.begin() + outcome.end;
            // Each successor is scored for the other player. Maximize its negation.
            weighted_sum -= outcome.multiplicity * *std::min_element(first_score, next_roll);
            first_score = next_roll;
        }

        const double score = weighted_sum / kOrderedRollCount;
        if (search_cache_.size() < kMaxCachedPositions) {
            search_cache_.emplace(key, score);
        }
        return score;
    }

    ValueNetwork* network_ = nullptr;
    const LeafBatch* custom_ = nullptr;
    std::unordered_map<Position, float, PositionHash> leaf_cache_;
    std::unordered_map<SearchKey, double, SearchKeyHash> search_cache_;
};

}  // namespace

std::vector<double> search_values(std::span<const Position> positions, int depth,
                                  const LeafBatch& evaluate) {
    if (depth < 0) throw std::invalid_argument("Negative depth");
    return Search(evaluate).evaluate_positions(positions, depth);
}

ScoredTurn best_move(const Position& position, Dice dice, ValueNetwork& network, int depth) {
    return best_move(legal_turns(position, dice), network, depth);
}

ScoredTurn best_move(std::span<const TurnResult> turns, ValueNetwork& network, int depth) {
    if (depth < 0) {
        throw std::invalid_argument("Search depth cannot be negative");
    }

    if (turns.empty()) {
        throw std::invalid_argument("Cannot choose a turn in a finished game");
    }

    std::vector<Position> successors;
    successors.reserve(turns.size());
    for (const auto& turn : turns) {
        successors.push_back(turn.position);
    }

    Search search(network);
    const auto scores = search.evaluate_positions(successors, depth);
    const auto lowest = std::ranges::min_element(scores);
    const auto index = static_cast<std::size_t>(lowest - scores.begin());
    return {turns[index], static_cast<float>(-*lowest)};
}

float expected_best_move_value(const Position& position, ValueNetwork& network) {
    Search search(network);
    return static_cast<float>(search.evaluate_positions(std::span(&position, 1), 1).front());
}

}  // namespace backgammon
