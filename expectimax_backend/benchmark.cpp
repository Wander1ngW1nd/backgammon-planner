#include "benchmark.hpp"
#include "static_value.hpp"
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <unordered_map>

namespace backgammon {
namespace bench {
using namespace std;
constexpr double inf = numeric_limits<double>::infinity();
struct Hash {
    size_t operator()(const Position &p) const {
        size_t h = static_cast<int>(p.side_to_move);
        for (auto v : p.points)
            h = h * 37 + (v + 15);
        for (auto v : p.bar)
            h = h * 37 + v;
        return h; // off is implied by conservation of checkers
    }
};

// Reproduce random.Random(seed) after Python seeds the 624-word MT state.
// random.choices uses random(), while shuffle/choice use getrandbits.
class Random {
    vector<unsigned> state;
    int i = 0;
    unsigned word() {
        unsigned pair = (state[i] & 0x80000000u) | (state[(i + 1) % 624] & 0x7fffffffu);
        unsigned y = state[i] =
            state[(i + 397) % 624] ^ (pair >> 1) ^ ((pair & 1) ? 0x9908b0dfu : 0);
        i = (i + 1) % 624;
        y ^= y >> 11;
        y ^= (y << 7) & 0x9d2c5680u;
        y ^= (y << 15) & 0xefc60000u;
        return y ^ (y >> 18);
    }

  public:
    explicit Random(const vector<unsigned> &seed) : state(seed) {
        if (state.size() != 625 || state.back() != 624)
            throw invalid_argument("Expected fresh MT state");
    }
    unsigned below(unsigned n) {
        unsigned v;
        do {
            v = word() >> countl_zero(n);
        } while (v >= n);
        return v;
    }
    int roll() {
        auto a = word() >> 5;
        auto b = word() >> 6;
        return int((a * 67108864.0 + b) * (36.0 / 9007199254740992.0));
    }
};
struct Rolls {
    array<Dice, 36> dice;
    array<int, 36> merged;
    Rolls() {
        int j = 0;
        for (int a = 1; a <= 6; ++a)
            for (int b = a + 1; b <= 6; ++b) {
                dice[j] = dice[j + 1] = {a, b};
                merged[j] = merged[j + 1] = j;
                j += 2;
            }
        for (int a = 1; a <= 6; ++a, ++j) {
            dice[j] = {a, a};
            merged[j] = j;
        }
    }
};
const Rolls rolls;

struct Engine {
    Kind kind;
    const Weights &weights;
    const LeafBatch &network;
    unordered_map<Position, double, Hash> cache;
    // Only depth-one nodes repeat below a depth-two root.
    unordered_map<Position, double, Hash> exact_one;
    long long leaves = 0, calls = 0, cuts = 0, probes = 0, replies = 0, simulations = 0,
              branches = 0;
    bool star = false;

    double reward(int v) const { return kind == Kind::Net ? v : clamp(v, -1, 1); }

    // One cache for a single turn, shared by probes and the main search.
    void fill(span<const Position> ps) {
        vector<Position> missing;
        for (auto &p : ps) {
            auto [it, fresh] = cache.try_emplace(p, 0);
            if (!fresh)
                continue;
            if (auto v = terminal_reward(p, p.side_to_move))
                it->second = reward(*v);
            else {
                ++leaves;
                if (kind == Kind::Net)
                    missing.push_back(p);
                else
                    it->second = heuristic(p, kind, weights);
            }
        }
        for (size_t i = 0; i < missing.size(); i += 512) {
            auto batch =
                span<const Position>(missing).subspan(i, min<size_t>(512, missing.size() - i));
            auto values = network(batch);
            ++calls;
            for (size_t j = 0; j < batch.size(); ++j) {
                if (!isfinite(values[j]))
                    throw runtime_error("Nonfinite NN value");
                cache.at(batch[j]) = values[j];
            }
        }
    }
    double leaf(const Position &p) {
        if (auto it = cache.find(p); it != cache.end())
            return it->second;
        fill(span(&p, 1));
        return cache.at(p);
    }
    struct Outcome {
        int weight;
        vector<TurnResult> moves;
        double best = -inf;
    };

    // Fail high returns a *lower* bound >= beta. Such a child cannot improve
    // its parent's maximum of negated scores. Never memoize a cut as exact.
    double chance(const Position &p, int depth, double beta) {
        if (auto v = terminal_reward(p, p.side_to_move))
            return reward(*v);
        if (!depth)
            return static_cast<float>(leaf(p));
        if (depth == 1) {
            if (auto it = exact_one.find(p); it != exact_one.end())
                return it->second;
        }
        if (cache.size() > 262144)
            cache.clear();
        array<Outcome, 21> outcomes;
        int j = 0;
        vector<Position> batch;
        bool probe = star && isfinite(beta);
        for (int a = 1; a <= 6; ++a)
            for (int b = a; b <= 6; ++b) {
                auto &o = outcomes[j++];
                o.weight = a == b ? 1 : 2;
                o.moves = legal_turns(p, {a, b});
                if (probe) {
                    // Use Rich only for move ordering. A probe is scored with the
                    // requested evaluator at the requested remaining depth.
                    auto pick = o.moves.begin();
                    double low = inf;
                    for (auto it = pick; it != o.moves.end(); ++it) {
                        auto &q = it->position;
                        double hint = terminal_reward(q, q.side_to_move)
                                          ? -inf
                                          : heuristic(q, Kind::Rich, weights);
                        if (hint < low) {
                            low = hint;
                            pick = it;
                        }
                    }
                    iter_swap(pick, o.moves.begin());
                    if (depth == 1)
                        batch.push_back(o.moves.front().position);
                }
            }
        auto bound = [&]() {
            double sum = 0;
            for (auto &o : outcomes)
                sum += o.weight * o.best;
            return sum / 36;
        };
        if (probe) {
            fill(batch);
            batch.clear();
            for (auto &o : outcomes) {
                o.best = -chance(o.moves.front().position, depth - 1, inf);
                ++probes;
            }
            // Star2: each roll's exact probe lower-bounds the mover's best
            // reply. Their weighted sum is valid even for an unbounded NN.
            if (bound() >= beta) {
                ++cuts;
                return bound();
            }
        }
        if (depth == 1) {
            for (auto &o : outcomes)
                for (size_t k = probe; k < o.moves.size(); ++k)
                    batch.push_back(o.moves[k].position);
            fill(batch);
        }
        for (auto &o : outcomes) {
            for (size_t k = probe; k < o.moves.size(); ++k) {
                auto &q = o.moves[k].position;
                double score = -chance(q, depth - 1, star ? -o.best : inf);
                o.best = max(o.best, score);
            }
            if (probe && depth > 1 && bound() >= beta) {
                ++cuts;
                return bound();
            }
        }
        double exact = bound();
        if (depth == 1 && exact_one.size() < 262144)
            exact_one.emplace(p, exact);
        return exact;
    }

    struct Node {
        Position pos;
        Dice dice{};
        bool chance = false, second = false;
        int visits = 0;
        double sum = 0;
        vector<ActionResult> actions;
        vector<unique_ptr<Node>> children;
        array<int, 36> by_roll{};
    };
    Node &select(Node &n, Player root, Random &rng, bool merge, bool &replied) {
        if (n.chance) {
            int r = rng.roll();
            if (merge)
                r = rolls.merged[r];
            int &slot = n.by_roll[r];
            if (!slot) {
                n.children.emplace_back(new Node{n.pos, rolls.dice[r]});
                slot = int(n.children.size());
            }
            return *n.children[slot - 1];
        }
        replied |= n.pos.side_to_move != root;
        if (n.children.empty() && n.actions.empty()) {
            n.actions = decisions(n.pos, n.dice, n.second);
            for (unsigned i = n.actions.size(); i > 1; --i)
                swap(n.actions[i - 1], n.actions[rng.below(i)]);
        }
        if (!n.actions.empty()) {
            auto a = n.actions.back();
            n.actions.pop_back();
            n.children.emplace_back(new Node{a.position, n.dice, !a.again, a.again});
            return *n.children.back();
        }
        double best = -inf, logn = log(n.visits);
        Node *selected = nullptr;
        double sign = n.pos.side_to_move == root ? 1 : -1;
        for (auto &ptr : n.children) {
            auto &c = *ptr;
            // Preserve Python's rounding before the sum, including tied UCTs.
            volatile double bonus = sqrt(2.0) * sqrt(logn / c.visits);
            double uct = sign * c.sum / c.visits + bonus;
            if (uct > best) {
                best = uct;
                selected = &c;
            }
        }
        return *selected;
    }

    double rollout(Node &n, Player root, Random &rng, int turns) {
        Position p = n.pos;
        Dice dice = n.dice;
        bool chance = n.chance, second = n.second;
        while (true) {
            if (auto v = terminal_reward(p, root))
                return reward(*v);
            if (turns > 500)
                return 0;
            if (chance)
                dice = rolls.dice[rng.roll()];
            auto acts = decisions(p, dice, second);
            auto a = acts[rng.below(acts.size())];
            turns += !second;
            p = a.position;
            chance = !a.again;
            second = a.again;
        }
    }
    Position uct(Position p, Dice dice, Random &rng, int budget, bool merge, bool playout,
                 int turns) {
        Player root = p.side_to_move;
        for (bool second : {false, true}) {
            Node tree{p, dice, false, second};
            auto actions = decisions(p, dice, second);
            if (!second)
                branches = actions.size();
            if (actions.size() == 1) {
                p = actions[0].position;
                if (actions[0].again)
                    continue;
                break;
            }
            vector<Node *> path;
            for (int i = 0; i < budget; ++i) {
                path.clear();
                Node *n = &tree;
                path.push_back(n);
                bool replied = false;
                int count = turns + second;
                while (n->visits || n == &tree) {
                    if (terminal_reward(n->pos, root) || count > 500)
                        break;
                    count += !n->chance && !n->second;
                    n = &select(*n, root, rng, merge, replied);
                    path.push_back(n);
                }
                ++simulations;
                replies += replied;
                double result;
                if (auto v = terminal_reward(n->pos, root))
                    result = reward(*v);
                else if (count > 500)
                    result = 0;
                else if (playout)
                    result = rollout(*n, root, rng, count);
                else
                    result = (n->pos.side_to_move == root ? 1 : -1) * leaf(n->pos);
                if (kind == Kind::Net)
                    result /= 3;
                for (auto q : path) {
                    ++q->visits;
                    q->sum += result;
                }
            }
            auto &winner =
                **max_element(tree.children.begin(), tree.children.end(), [](auto &a, auto &b) {
                    return pair{a->visits, a->sum} < pair{b->visits, b->sum};
                });
            p = winner.pos;
            if (!winner.second)
                break;
        }
        return p;
    }
};
} // namespace bench

RunResult benchmark(const Position &root, Dice dice, const std::vector<Position> &options,
                    std::string method, std::string kind, int depth, int budget,
                    const std::vector<unsigned> &rng, bool merge, int turns, const Weights &weights,
                    const LeafBatch &network) {
    using namespace bench;
    if (options.empty() || budget < 1 || depth < 0 || depth > 2 || dice.first < 1 ||
        dice.first > dice.second || dice.second > 6)
        throw std::invalid_argument("Invalid search arguments");
    Kind k =
        std::map<std::string, Kind>{
            {"pip", Kind::Pip}, {"rich", Kind::Rich}, {"hybrid", Kind::Hybrid}, {"net", Kind::Net}}
            .at(kind);
    Engine engine{k, weights, network};
    RunResult r;
    if (method == "uct" || method == "rollout" || method == "random") {
        Random random(rng);
        if (method == "random")
            r.index = random.below(options.size());
        else {
            auto end = engine.uct(root, dice, random, budget, merge, method == "rollout", turns);
            auto it = std::find(options.begin(), options.end(), end);
            if (it == options.end())
                throw std::runtime_error("UCT returned an unknown successor");
            r.index = it - options.begin();
        }
    } else {
        if (method != "full" && method != "star2")
            throw std::invalid_argument("Unknown search");
        engine.star = method == "star2";
        if (!depth)
            engine.fill(options);
        r.score = -inf;
        for (int i = 0; i < int(options.size()); ++i) {
            auto score = -engine.chance(options[i], depth, engine.star ? -r.score : inf);
            if (score > r.score) {
                r.score = score;
                r.index = i;
            }
        }
    }
    r.counts = {{"leaves", engine.leaves},    {"batches", engine.calls},
                {"cutoffs", engine.cuts},     {"probes", engine.probes},
                {"replies", engine.replies},  {"simulations", engine.simulations},
                {"branches", engine.branches}};
    return r;
}
} // namespace backgammon
