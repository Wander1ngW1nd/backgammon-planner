#pragma once

#include "position.hpp"

#include <span>
#include <functional>

namespace backgammon {

class ValueNetwork;

using LeafBatch = std::function<std::vector<float>(std::span<const Position>)>;
// Return values for the player about to roll. Custom evaluators use win/loss terminals.
std::vector<double> search_values(std::span<const Position> positions, int depth,
                                  const LeafBatch& evaluate);

struct ScoredTurn {
    TurnResult turn;
    float value;  // Expected points for the player making this turn.
};

// seconds <= 0 and max_evals <= 0 mean "no limit".
struct SearchLimits {
    double seconds = 0;
    int max_evals = 0;
};

struct SearchInfo {
    int eval_calls = 0;
    bool complete = true;
};

// The current dice are known. Depth counts additional full turns after this one.
// At depth zero the resulting board is evaluated directly.
ScoredTurn best_move(const Position& position, Dice dice, ValueNetwork& network, int depth = 0);
ScoredTurn best_move(std::span<const TurnResult> turns, ValueNetwork& network, int depth);
ScoredTurn best_move(std::span<const TurnResult> turns, ValueNetwork& network, int depth,
                     SearchLimits limits, SearchInfo& info);

// Exact one-turn Bellman target before rolling, from the perspective of side_to_move.
float expected_best_move_value(const Position& position, ValueNetwork& network);

}  // namespace backgammon
