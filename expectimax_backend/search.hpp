#pragma once

#include "position.hpp"

#include <span>

namespace backgammon {

class ValueNetwork;

struct ScoredTurn {
    TurnResult turn;
    float value;  // Expected points for the player making this turn.
};

// The current dice are known. Depth counts additional full turns after this one.
// At depth zero the resulting board is evaluated directly.
ScoredTurn best_move(const Position& position, Dice dice, ValueNetwork& network, int depth = 0);
ScoredTurn best_move(std::span<const TurnResult> turns, ValueNetwork& network, int depth);

// Exact one-turn Bellman target before rolling, from the perspective of side_to_move.
float expected_best_move_value(const Position& position, ValueNetwork& network);

}  // namespace backgammon
