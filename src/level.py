#File format used by the level editor, trainer and player

import hashlib
import json
from pathlib import Path


GRID_COLUMNS = 32
GRID_ROWS = 15
TILE_SIZE = 16
COLORS = {
    "empty": "#000000",
    "ground": "#563414",
    "brick": "#64461e",
    "question": "#00b4dc",
    "pipe": "#00aa00",
    "start": "#787878",
    "goal": "#00dcdc",
}


def new_grid():
    tiles = [["empty"] * GRID_COLUMNS for _ in range(GRID_ROWS)]
    tiles[-1] = ["ground"] * GRID_COLUMNS
    tiles[-2][1] = "start"
    tiles[-2][-2] = "goal"
    return tiles


def load_level(path):
    level = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(level, dict) or level.get("version") != 1:
        raise ValueError("Unsupported custom level format")
    tiles = level.get("tiles")
    if not isinstance(tiles, list) or len(tiles) != GRID_ROWS:
        raise ValueError("Custom levels must have 15 rows")
    for row in tiles:
        if not isinstance(row, list) or len(row) != GRID_COLUMNS:
            raise ValueError("Each row must have 32 tiles")
        for tile in row:
            if not isinstance(tile, str) or tile not in COLORS:
                raise ValueError(f"Unknown tile: {tile}")
    return level


def save_level(path, tiles):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    level = {"version": 1, "name": path.stem, "tiles": tiles}
    path.write_text(json.dumps(level, indent=2), encoding="utf-8")


def level_fingerprint(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def model_level_metadata_path(model_path):
    return f"{model_path}.level.json"


def model_matches_level(model_path, level_path):
    metadata = Path(model_level_metadata_path(model_path))
    try:
        saved = json.loads(metadata.read_text(encoding="utf-8"))
        return isinstance(saved, dict) and saved.get("level_fingerprint") == level_fingerprint(level_path)
    except (OSError, ValueError):
        return False


def save_metadata(model_path, level_path, fingerprint):
    metadata = {
        "level_fingerprint": fingerprint,
        "level_path": str(Path(level_path).absolute()),
    }
    path = Path(model_level_metadata_path(model_path))
    temporary = path.with_suffix(".json.tmp")
    temporary.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    temporary.replace(path)
