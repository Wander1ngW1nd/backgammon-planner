#include "position.hpp"

#include <algorithm>
#include <span>
#include <stdexcept>
#include <utility>

namespace backgammon {
namespace {

constexpr int kHomeSize = 6;
constexpr int kMaxMovesPerTurn = 4;

bool is_point(int point) {
    return point >= 0 && point < kPointCount;
}

bool is_finished(const Position& position) {
    return position.borne_off[0] == kCheckerCount || position.borne_off[1] == kCheckerCount;
}

bool all_on_board_checkers_in_home(const Position& position, Player player, int sign) {
    for (int relative_point = kHomeSize; relative_point < kPointCount; ++relative_point) {
        const int point = perspective_point(relative_point, player);
        if (sign * position.points[point] > 0) {
            return false;
        }
    }
    return true;
}

bool apply_checker_move(Position& position, CheckerMove move) {
    const Player player = position.side_to_move;
    const int own = static_cast<int>(player);
    const int other = 1 - own;
    const int sign = player == Player::White ? 1 : -1;
    const bool from_bar = move.from == kBar;

    if (from_bar) {
        if (position.bar[own] == 0 || !is_point(move.to) ||
            perspective_point(move.to, player) < kPointCount - kHomeSize) {
            return false;
        }
    } else if (!is_point(move.from) || position.bar[own] != 0 ||
               sign * position.points[move.from] <= 0) {
        return false;
    }

    if (move.to == kOff) {
        if (!all_on_board_checkers_in_home(position, player, sign)) {
            return false;
        }
        position.points[move.from] -= sign;
        ++position.borne_off[own];
        return true;
    }

    if (!is_point(move.to) || sign * position.points[move.to] <= -2) {
        return false;
    }

    if (!from_bar) {
        const int distance = sign * (move.from - move.to);
        if (distance < 1 || distance > 6) {
            return false;
        }
        position.points[move.from] -= sign;
    } else {
        --position.bar[own];
    }

    if (sign * position.points[move.to] == -1) {
        ++position.bar[other];
        position.points[move.to] = 0;
    }
    position.points[move.to] += sign;
    return true;
}

struct TurnSearch {
    // Use as many dice as possible. If only one can be played, prefer the larger.
    std::pair<std::size_t, int> best_rank{};
    std::vector<TurnResult> turns;

    void record(const Position& position, const Turn& moves, int first_die) {
        const auto rank = std::pair{moves.size(), moves.size() == 1 ? first_die : 0};
        if (rank < best_rank) {
            return;
        }
        if (rank > best_rank) {
            best_rank = rank;
            turns.clear();
        }

        Position next = position;
        next.side_to_move = opponent(next.side_to_move);
        const auto same_position = [&next](const TurnResult& turn) { return turn.position == next; };
        if (std::ranges::none_of(turns, same_position)) {
            turns.push_back({moves, next});
        }
    }
};

template<class Collector>
void search_turns(const Position& position, std::span<const int> dice, int first_die, Turn& moves,
                  Collector& search) {
    if (dice.empty() || is_finished(position)) {
        search.record(position, moves, first_die);
        return;
    }

    bool played = false;
    const auto try_move = [&](CheckerMove move) {
        Position next = position;
        if (apply_checker_move(next, move)) {
            played = true;
            moves.push_back(move);
            search_turns(next, dice.subspan(1), first_die, moves, search);
            moves.pop_back();
        }
    };

    const int die = dice.front();
    const Player player = position.side_to_move;
    const int own = static_cast<int>(player);
    const int sign = player == Player::White ? 1 : -1;

    if (position.bar[own] != 0) {
        try_move({kBar, perspective_point(kPointCount - die, player)});
    } else {
        int farthest = -1;
        for (int relative = kPointCount - 1; relative >= 0; --relative) {
            const int point = perspective_point(relative, player);
            if (sign * position.points[point] <= 0) {
                continue;
            }
            if (farthest == -1) {
                farthest = relative;
            }
            if (relative >= die) {
                try_move({point, perspective_point(relative - die, player)});
            } else if (farthest < kHomeSize && (relative + 1 == die || relative == farthest)) {
                try_move({point, kOff});
            }
        }
    }

    if (!played) {
        search.record(position, moves, first_die);
    }
}

}  // namespace

std::vector<ActionResult> decisions(const Position &position, Dice dice, bool second) {
    struct Collector {
        std::vector<ActionResult> out;
        std::pair<std::size_t, int> best{};
        int high;
        bool split;
        void record(const Position &p, const Turn &moves, int first) {
            const auto rank = std::pair{moves.size(), moves.size() == 1 ? first : 0};
            if (rank < best)
                return;
            if (rank > best) {
                best = rank;
                out.clear();
            }
            auto digit = [&](unsigned i) {
                if (i >= moves.size())
                    return 25;
                int from = moves[i].from;
                return from == kBar ? 24 : 23 - from;
            };
            const int id = digit(0) + 26 * digit(1) + (moves.empty() || first != high ? 676 : 0);
            const bool again = split && moves.size() == 2 && !is_finished(p);
            Position next = p;
            if (!again)
                next.side_to_move = opponent(p.side_to_move);
            out.push_back({id, next, again});
        }
    };
    Collector c{{}, {}, std::max(dice.first, dice.second), !second && dice.first == dice.second};
    Turn moves;
    std::array order{dice.first, dice.second};
    search_turns(position, order, order[0], moves, c);
    if (dice.first != dice.second) {
        std::swap(order[0], order[1]);
        search_turns(position, order, order[0], moves, c);
    }
    std::ranges::sort(c.out, {}, &ActionResult::id);
    c.out.erase(
        std::unique(c.out.begin(), c.out.end(), [](auto &a, auto &b) { return a.id == b.id; }),
        c.out.end());
    return std::move(c.out);
}

Position Position::initial() {
    Position position;
    position.points[5] = 5;
    position.points[7] = 3;
    position.points[12] = 5;
    position.points[23] = 2;
    for (int point : {5, 7, 12, 23}) {
        position.points[perspective_point(point, Player::Black)] = -position.points[point];
    }
    return position;
}

bool apply_move(Position& position, const Turn& turn) {
    if (turn.size() > kMaxMovesPerTurn || is_finished(position)) {
        return false;
    }

    Position next = position;
    const int own = static_cast<int>(next.side_to_move);
    for (CheckerMove move : turn) {
        if (next.borne_off[own] == kCheckerCount || !apply_checker_move(next, move)) {
            return false;
        }
    }
    next.side_to_move = opponent(next.side_to_move);
    position = next;
    return true;
}

std::vector<TurnResult> legal_turns(const Position& position, Dice dice) {
    if (dice.first < 1 || dice.first > 6 || dice.second < 1 || dice.second > 6) {
        throw std::invalid_argument("Dice values must be between 1 and 6");
    }
    if (is_finished(position)) {
        return {};
    }

    TurnSearch search;
    Turn moves;
    moves.reserve(kMaxMovesPerTurn);
    if (dice.first == dice.second) {
        const std::array sequence{dice.first, dice.first, dice.first, dice.first};
        search_turns(position, sequence, dice.first, moves, search);
    } else {
        const std::array first_order{dice.first, dice.second};
        const std::array second_order{dice.second, dice.first};
        search_turns(position, first_order, dice.first, moves, search);
        search_turns(position, second_order, dice.second, moves, search);
    }
    return std::move(search.turns);
}

std::optional<int> terminal_reward(const Position& position, Player perspective) {
    if (!is_finished(position)) {
        return std::nullopt;
    }

    const Player winner = position.borne_off[0] == kCheckerCount ? Player::White : Player::Black;
    const int loser = static_cast<int>(opponent(winner));
    int points = 1;
    if (position.borne_off[loser] == 0) {
        const int loser_sign = winner == Player::White ? -1 : 1;
        bool in_winner_home = false;
        for (int relative = 0; relative < kHomeSize; ++relative) {
            const int point = perspective_point(relative, winner);
            in_winner_home |= loser_sign * position.points[point] > 0;
        }
        points = position.bar[loser] != 0 || in_winner_home ? 3 : 2;
    }
    return perspective == winner ? points : -points;
}

}  // namespace backgammon
