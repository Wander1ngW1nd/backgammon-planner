#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "evaluator.hpp"
#include "search.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using backgammon::kPointCount;
using Board = std::array<int, kPointCount + 4>;

class ModelSearch {
public:
    explicit ModelSearch(const std::string& path)
        : network_(backgammon::ValueNetwork::from_checkpoint(path)) {}

    std::pair<std::size_t, float> best_successor(const std::vector<Board>& boards,
                                                int next_player, int depth) {
        if (next_player != 0 && next_player != 1) {
            throw std::invalid_argument("The next player must be 0 or 1");
        }
        std::vector<backgammon::TurnResult> turns;
        turns.reserve(boards.size());
        for (const auto& board : boards) {
            backgammon::Position position;
            std::copy_n(board.begin(), kPointCount, position.points.begin());
            std::copy_n(board.begin() + kPointCount, 2, position.bar.begin());
            std::copy_n(board.begin() + kPointCount + 2, 2, position.borne_off.begin());
            position.side_to_move = static_cast<backgammon::Player>(next_player);
            turns.push_back({{}, position});
        }

        const auto best = backgammon::best_move(turns, network_, depth);
        const auto match = std::ranges::find(turns, best.turn.position, &backgammon::TurnResult::position);
        return {static_cast<std::size_t>(match - turns.begin()), best.value};
    }

private:
    backgammon::ValueNetwork network_;
};

}  // namespace

PYBIND11_MODULE(_backgammon_search, module) {
    pybind11::class_<ModelSearch>(module, "ModelSearch")
        .def(pybind11::init<const std::string&>())
        .def("best_successor", &ModelSearch::best_successor);
}
