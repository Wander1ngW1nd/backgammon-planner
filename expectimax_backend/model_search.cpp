#include <pybind11/pybind11.h>
#include <pybind11/stl.h>

#include "evaluator.hpp"
#include "search.hpp"
#include "benchmark.hpp"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <string>
#include <tuple>
#include <vector>

namespace {

using backgammon::kPointCount;
using Board = std::array<int, kPointCount + 4>;

std::vector<backgammon::Position> decode(const std::vector<Board>& boards, int next_player) {
    if (next_player != 0 && next_player != 1) {
        throw std::invalid_argument("The next player must be 0 or 1");
    }
    std::vector<backgammon::Position> turns;
    turns.reserve(boards.size());
    for (const auto& board : boards) {
        backgammon::Position position;
        std::copy_n(board.begin(), kPointCount, position.points.begin());
        std::copy_n(board.begin() + kPointCount, 2, position.bar.begin());
        std::copy_n(board.begin() + kPointCount + 2, 2, position.borne_off.begin());
        position.side_to_move = static_cast<backgammon::Player>(next_player);
        turns.push_back(position);
    }

    return turns;
}

std::vector<backgammon::TurnResult> turns_from(const std::vector<Board>& boards,
                                               int next_player) {
    std::vector<backgammon::TurnResult> turns;
    for (const auto& position : decode(boards, next_player)) {
        turns.push_back({{}, position});
    }
    return turns;
}

class ModelSearch {
  public:
    explicit ModelSearch(const std::string& path)
        : network_(backgammon::ValueNetwork::from_checkpoint(path)) {}

    std::pair<std::size_t, float> best_successor(const std::vector<Board>& boards,
                                                int next_player, int depth) {
        const auto turns = turns_from(boards, next_player);
        const auto best = backgammon::best_move(turns, network_, depth);
        const auto match =
            std::ranges::find(turns, best.turn.position, &backgammon::TurnResult::position);
        return {static_cast<std::size_t>(match - turns.begin()), best.value};
    }

    std::tuple<std::size_t, float, int, bool> best_successor_limited(
        const std::vector<Board>& boards, int next_player, int depth, double seconds, int max_evals) {
        const auto turns = turns_from(boards, next_player);
        backgammon::SearchInfo info;
        const auto best = backgammon::best_move(
            turns, network_, depth, backgammon::SearchLimits{seconds, max_evals}, info);
        if (!info.complete) {
            return {0, 0.f, info.eval_calls, false};
        }
        const auto match = std::ranges::find(turns, best.turn.position, &backgammon::TurnResult::position);
        return {static_cast<std::size_t>(match - turns.begin()), best.value, info.eval_calls, true};
    }

    void contact_weights(const std::vector<std::vector<float>>& w) {
        const std::array<size_t, 6> sizes{202 * 96, 96, 96 * 48, 48, 48, 1};
        if (w.size() != 6)
            throw std::invalid_argument("Expected six weight arrays");
        for (size_t i = 0; i < 6; ++i)
            if (w[i].size() != sizes[i])
                throw std::invalid_argument("Wrong contact layer shape");
        weights_.layers = w;
        // Match the exact float32 ufunc used in the original hybrid evaluator.
        // libm tanhf can change UCT tie breaks even at a one-ulp difference.
        auto np = pybind11::module_::import("numpy");
        weights_.tanh32 = [f = np.attr("tanh"), dtype = np.attr("float32")](float x) {
            return f(dtype(x)).cast<float>();
        };
    }

    auto run(const Board& board, int player, std::array<int, 2> dice,
             const std::vector<Board>& options, std::string method, std::string kind, int depth,
             int budget, const std::vector<unsigned>& rng, bool merge, int turns) {
        if (kind == "hybrid" && weights_.layers.empty())
            throw std::invalid_argument("Missing weights");
        auto result = backgammon::benchmark(decode({board}, player).front(), {dice[0], dice[1]},
                                            decode(options, 1 - player), method, kind, depth,
                                            budget, rng, merge, turns, weights_,
                                            [&](std::span<const backgammon::Position> batch) {
                                                std::vector<backgammon::Features> inputs;
                                                inputs.reserve(batch.size());
                                                for (auto &p : batch)
                                                    inputs.push_back(backgammon::encode(p));
                                                return network_.evaluate_batch(inputs);
                                            });
        return std::make_tuple(result.index, result.score, result.counts);
    }

  private:
    backgammon::Weights weights_;
    backgammon::ValueNetwork network_;
};

} // namespace

PYBIND11_MODULE(_backgammon_search, module) {
    module.def("custom_values", [](const std::vector<Board> &boards, int player, int depth,
                                   pybind11::function evaluate) {
        const auto positions = decode(boards, player);
        return backgammon::search_values(positions, depth, [&](auto batch) {
            // All nonterminal leaves have the same player at fixed depth.
            std::vector<Board> encoded;
            encoded.reserve(batch.size());
            for (const auto &pos : batch) {
                Board b{};
                std::copy_n(pos.points.begin(), 24, b.begin());
                std::copy_n(pos.bar.begin(), 2, b.begin() + 24);
                std::copy_n(pos.borne_off.begin(), 2, b.begin() + 26);
                encoded.push_back(b);
            }
            return evaluate(encoded, static_cast<int>(batch.front().side_to_move))
                .template cast<std::vector<float>>();
        });
    });
    pybind11::class_<ModelSearch>(module, "ModelSearch")
        .def(pybind11::init<const std::string&>())
        .def("best_successor", &ModelSearch::best_successor)
        .def("run", &ModelSearch::run)
        .def("contact_weights", &ModelSearch::contact_weights)
        .def("best_successor_limited", &ModelSearch::best_successor_limited);
}
