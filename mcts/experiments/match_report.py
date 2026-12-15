"""Read and checkpoint paired match results."""

import json
from pathlib import Path
from tempfile import NamedTemporaryFile


def load_report(path: Path, metadata: dict, *, resume: bool) -> dict:
    if not resume:
        if path.exists():
            raise ValueError(f"{path} already exists. Use --resume or choose a new output file.")
        return {"metadata": metadata}

    with path.open(encoding="utf-8") as file:
        report = json.load(file)
    if not isinstance(report, dict) or report.get("metadata") != metadata:
        raise ValueError("The saved report has a different run configuration or source snapshot.")
    return report


def save_report(path: Path, report: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    file = NamedTemporaryFile(
        mode="w", encoding="utf-8", dir=path.parent, prefix=f".{path.name}.", delete=False,
    )
    temporary = Path(file.name)
    try:
        with file:
            json.dump(report, file, indent=2)
            file.write("\n")
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def recorded_pairs(
    rows: list[dict], seeds: list[tuple[int, int, int]], variants: tuple[str, str]
) -> dict[int, tuple[dict, dict]]:
    """Index complete pairs and reject mismatched or duplicate checkpoint rows."""
    expected = {dice: (planner, opponent) for dice, planner, opponent in seeds}
    pairs = {}
    if len(rows) % 2:
        raise ValueError("The saved series contains an incomplete pair.")
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        dice = first["rolls"]
        if dice in pairs or dice not in expected:
            raise ValueError(f"Unexpected or duplicate dice seed {dice}.")
        for row, variant in zip((first, second), variants, strict=True):
            if (
                row["rolls"] != dice or row["variant"] != variant
                or (row["ours_seed"], row["opponent_seed"]) != expected[dice]
                or [game["seat"] for game in row["games"]] != [0, 1]
            ):
                raise ValueError(f"The saved pair for dice seed {dice} has different settings.")
            if any(game["result"] not in (-1, 0, 1) for game in row["games"]):
                raise ValueError(f"The saved pair for dice seed {dice} has invalid results.")
        pairs[dice] = (first, second)
    return pairs
