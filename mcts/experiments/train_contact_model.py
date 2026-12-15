"""Train the contact evaluator from the labelled boards collected for E6."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np

from mcts.contact_evaluation import _WEIGHT_NAMES, _contact_features

_TRAINING_SEED = 16684035
_VALIDATION_SIZE = 5000
_EPOCHS = 30
_BATCH_SIZE = 512


def train(boards: np.ndarray, wins: np.ndarray) -> tuple[int, float, list[np.ndarray]]:
    rng = np.random.default_rng(_TRAINING_SEED)
    order = rng.permutation(len(wins))
    features = _contact_features(boards[order])
    targets = (2 * wins[order] - 1).reshape(-1, 1)
    train_features, val_features = features[:-_VALIDATION_SIZE], features[-_VALIDATION_SIZE:]
    train_targets, val_targets = targets[:-_VALIDATION_SIZE], targets[-_VALIDATION_SIZE:]

    def initialize(inputs: int, outputs: int) -> np.ndarray:
        scale = np.float32((2 / inputs) ** 0.5)
        return rng.standard_normal((inputs, outputs), dtype=np.float32) * scale

    parameters = [
        initialize(features.shape[1], 96), np.zeros(96, np.float32),
        initialize(96, 48), np.zeros(48, np.float32),
        initialize(48, 1) * 0.2, np.zeros(1, np.float32),
    ]
    first_moments = [np.zeros_like(param) for param in parameters]
    second_moments = [np.zeros_like(param) for param in parameters]
    step = 0
    best_epoch = 0
    best_rmse = float("inf")
    best_weights = []

    for epoch in range(_EPOCHS):
        order = rng.permutation(len(train_targets))
        learning_rate = 0.0015 * (0.25 + 0.75 * (1 - epoch / _EPOCHS))
        for start in range(0, len(order), _BATCH_SIZE):
            indices = order[start:start + _BATCH_SIZE]
            batch, expected = train_features[indices], train_targets[indices]
            w1, b1, w2, b2, w3, b3 = parameters
            first_layer = np.maximum(0, batch @ w1 + b1)
            second_layer = np.maximum(0, first_layer @ w2 + b2)
            predicted = np.tanh(second_layer @ w3 + b3)

            # With tanh(z) = 2 * sigmoid(2z) - 1, this is the gradient of
            # binary cross-entropy against the teacher's soft probabilities.
            output_grad = (predicted - expected) / len(batch)
            second_grad = (output_grad @ w3.T) * (second_layer > 0)
            first_grad = (second_grad @ w2.T) * (first_layer > 0)
            gradients = (
                batch.T @ first_grad, first_grad.sum(0),
                first_layer.T @ second_grad, second_grad.sum(0),
                second_layer.T @ output_grad, output_grad.sum(0),
            )
            step += 1
            adjusted = learning_rate * (1 - 0.999**step)**0.5 / (1 - 0.9**step)
            for param, moment, variance, grad in zip(
                parameters, first_moments, second_moments, gradients, strict=True
            ):
                moment *= 0.9
                moment += 0.1 * grad
                variance *= 0.999
                variance += 0.001 * grad**2
                param -= adjusted * moment / (np.sqrt(variance) + 1e-8)

        w1, b1, w2, b2, w3, b3 = parameters
        first = np.maximum(0, val_features @ w1 + b1)
        second = np.maximum(0, first @ w2 + b2)
        predicted = np.tanh(second @ w3 + b3)
        rmse = float(np.sqrt(np.mean((predicted - val_targets)**2)))
        print(f"Epoch {epoch + 1:2d}/{_EPOCHS}: validation RMSE {rmse:.8f}", flush=True)
        if rmse < best_rmse:
            best_epoch = epoch + 1
            best_rmse = rmse
            best_weights = [param.copy() for param in parameters]

    return best_epoch, best_rmse, best_weights


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True, help="Teacher NPZ file from data collection")
    parser.add_argument("--output", type=Path, required=True, help="Path for the reconstructed weight archive")
    args = parser.parse_args()

    with np.load(args.data) as data:
        boards = data["boards"]
        wins = data["wins"]
    if len(wins) <= _VALIDATION_SIZE:
        parser.error(f"--data must contain more than {_VALIDATION_SIZE} labelled boards")

    epoch, rmse, weights = train(boards, wins)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("wb") as file:
        np.savez_compressed(file, **dict(zip(_WEIGHT_NAMES, weights, strict=True)))
    print(f"Saved epoch {epoch} to {args.output}, validation RMSE {50 * rmse:.4f} pp")


if __name__ == "__main__":
    main()
