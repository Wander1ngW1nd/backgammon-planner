"""Shared backgammon backend for the Planning Algorithms project."""

from .agents import AGENTS, Agent, GreedyAgent, RandomAgent, make_agent, register
from .engine import (
    NUM_CHECKERS, NUM_POINTS, OPENING_ROLLS, ROLLS, Roll, State, chance_outcomes,
    clear_cache, is_terminal, legal_moves, legal_moves_with_notation, render, result,
    sample_roll, start_game,
)
from .evaluation import evaluate, evaluate_for, features
# play_game / play_match / summarize live in bgbackend.tournament
