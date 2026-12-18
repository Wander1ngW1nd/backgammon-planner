#pragma once

#include <array>
#include <cstdint>
#include <optional>
#include <vector>

namespace backgammon {

inline constexpr int kPointCount = 24;
inline constexpr int kCheckerCount = 15;
inline constexpr int kBar = -1;
inline constexpr int kOff = kPointCount;

enum class Player { White, Black };

struct Position {
    // Positive counts are White, negative counts are Black. White moves toward 0.
    std::array<std::int8_t, kPointCount> points{};
    std::array<std::uint8_t, 2> bar{};
    std::array<std::uint8_t, 2> borne_off{};
    Player side_to_move = Player::White;

    static Position initial();
    bool operator==(const Position&) const = default;
};

struct CheckerMove {
    int from;  // Board index or kBar.
    int to;    // Board index or kOff.
};

using Turn = std::vector<CheckerMove>;

struct Dice {
    int first;
    int second;
};

struct TurnResult {
    Turn moves;
    Position position;
};

// Applies a complete turn, including an empty turn for a forced pass.
// The caller chooses a turn legal for the actual dice. This function checks
// board constraints and leaves the original position intact on failure.
bool apply_move(Position& position, const Turn& turn);

// OpenSpiel decision order, retaining distinct actions and half-doubles.
struct ActionResult { int id; Position position; bool again; };
std::vector<ActionResult> decisions(const Position&, Dice, bool second = false);

// Returns one representative per legal resulting position. A forced pass has no moves.
std::vector<TurnResult> legal_turns(const Position& position, Dice dice);

// A signed result in points, available once a player has borne off all checkers.
std::optional<int> terminal_reward(const Position& position, Player perspective);

constexpr Player opponent(Player player) {
    return player == Player::White ? Player::Black : Player::White;
}

// Reversing the board gives each player the same indexes for home (0 through 5).
constexpr int perspective_point(int point, Player player) {
    return player == Player::White ? point : kPointCount - 1 - point;
}

}  // namespace backgammon
