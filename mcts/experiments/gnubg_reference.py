"""Map OpenSpiel boards to GNU Backgammon's cubeless single-game reference."""

from functools import lru_cache

import gnubg
import pyspiel

from mcts.contact_evaluation import _oriented_checkers

Board = tuple[tuple[int, ...], tuple[int, ...]]
CUBE = gnubg.cube_info(
    cube=1, cubeowner=-1, move=1, matchto=1, score=(0, 0),
    crawford=False, jacoby=False, beavers=0,
)
EVALUATION = {ply: gnubg.eval_context(False, ply, True, True, 0.0) for ply in (0, 2)}


def ordered_board(state: pyspiel.State, player_on_roll: int) -> Board:
    layout = _oriented_checkers(state)
    return layout[1 - player_on_roll], layout[player_on_roll]


@lru_cache(maxsize=65_536)
def win_probability(board: Board, plies: int = 0) -> float:
    return gnubg.evaluate(board, CUBE, EVALUATION[plies])[0]


def check_board_orientation(game: pyspiel.Game) -> None:
    initial = game.new_initial_state()
    board = ordered_board(initial, 0)
    if gnubg.position_id(board) != "4HPwATDgc/ABMA":
        raise ValueError("GNU Backgammon's starting position ID does not match OpenSpiel.")

    near = (1,) + (0,) * 24
    far = (0,) * 23 + (15, 0)
    if not (win_probability((far, near)) > 0.99 and win_probability((near, far)) < 0.01):
        raise ValueError("GNU Backgammon's board rows are not oriented by the player on roll.")

    state = initial.child(2)
    if "roll: 13" not in initial.action_to_string(initial.current_player(), 2):
        raise ValueError("OpenSpiel's opening action 2 is not a 3–1 roll.")
    player = state.current_player()
    scores = {
        action: 1 - win_probability(ordered_board(state.child(action), 1 - player))
        for action in state.legal_actions()
    }
    best = max(scores, key=scores.__getitem__)
    gnu_move = gnubg.find_best_moves(board, CUBE, EVALUATION[0], (3, 1))[0]
    if "8/5 6/5" not in state.action_to_string(player, best):
        raise ValueError("The opening 3–1 board check expected 8/5 6/5.")
    if not abs(scores[best] - (1 + gnu_move["score"]) / 2) < 1e-6:
        raise ValueError("The two GNU Backgammon scores for the opening 3–1 disagree.")
