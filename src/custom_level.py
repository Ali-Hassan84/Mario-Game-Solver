import hashlib
import json
import os
from functools import lru_cache

import cv2
import numpy as np
import setuptools  # noqa: F401

from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
from nes_py.wrappers import JoypadSpace
import gym_super_mario_bros

from src.env import process_frame


TILE_SIZE = 16
SCREEN_WIDTH = 256
SCREEN_HEIGHT = 240
GRID_COLUMNS = 32
GRID_ROWS = 15
SOLID_TILES = {"ground", "brick", "question", "pipe"}
COLORS = {
    "empty": (0, 0, 0),
    "ground": (86, 52, 20),
    "brick": (100, 70, 30),
    "question": (0, 180, 220),
    "pipe": (0, 170, 0),
    "start": (120, 120, 120),
    "goal": (0, 220, 220),
}


def _sprite_from_screen(screen, x, y, background):
    sprite = screen[y:y + TILE_SIZE, x:x + TILE_SIZE].copy()
    mask = np.any(sprite != background, axis=2).astype(np.uint8) * 255
    return cv2.cvtColor(sprite, cv2.COLOR_RGB2BGR), mask


@lru_cache(maxsize=1)
def sprite_library():
    env = gym_super_mario_bros.make("SuperMarioBros-1-1-v0")
    env.reset()
    initial = env.screen.copy()

    env = JoypadSpace(env, SIMPLE_MOVEMENT)
    for _ in range(200):
        _, _, done, _ = env.step(2)
        if done:
            break
    later = env.screen.copy()
    env.close()

    sky = initial[0, 0]
    sprites = {
        "mario": _sprite_from_screen(initial, 40, 176, sky),
        "ground": (cv2.cvtColor(initial[208:224, 0:16], cv2.COLOR_RGB2BGR), np.full((16, 16), 255, np.uint8)),
        "question": _sprite_from_screen(later, 112, 144, sky),
        "brick": _sprite_from_screen(later, 128, 144, sky),
        "pipe_top": _sprite_from_screen(later, 224, 176, sky),
        "pipe_body": _sprite_from_screen(later, 224, 192, sky),
    }
    return sprites


def load_level(path):
    with open(path, "r", encoding="utf-8") as level_file:
        level = json.load(level_file)

    if level.get("version") != 1:
        raise ValueError("Unsupported custom level format")
    if not isinstance(level.get("tiles"), list) or not level["tiles"]:
        raise ValueError("Level must contain a tile grid")

    height = len(level["tiles"])
    width = len(level["tiles"][0])
    if (height != GRID_ROWS or width != GRID_COLUMNS
            or any(len(row) != GRID_COLUMNS for row in level["tiles"])):
        raise ValueError("Custom levels must be 15 rows by 32 columns")

    allowed = set(COLORS)
    if any(tile not in allowed for row in level["tiles"] for tile in row):
        raise ValueError("Level contains an unknown tile")

    return level


def level_fingerprint(path):
    with open(path, "rb") as level_file:
        return hashlib.sha256(level_file.read()).hexdigest()


def model_level_metadata_path(model_path):
    return "{}.level.json".format(model_path)


def model_matches_level(model_path, level_path):
    metadata_path = model_level_metadata_path(model_path)
    if not os.path.isfile(metadata_path):
        return False
    try:
        with open(metadata_path, "r", encoding="utf-8") as metadata_file:
            metadata = json.load(metadata_file)
        return metadata.get("level_fingerprint") == level_fingerprint(level_path)
    except (OSError, ValueError, json.JSONDecodeError):
        return False


class CustomLevelEnv:
    def __init__(self, level_path):
        self.level = load_level(level_path)
        self.tiles = self.level["tiles"]
        self.height = len(self.tiles)
        self.width = len(self.tiles[0])
        self.world_width = self.width * TILE_SIZE
        self.world_height = self.height * TILE_SIZE
        self.start = self._find_tile("start")
        explicit_goal = self._find_tile("goal")
        self.has_explicit_goal = explicit_goal is not None
        self.goal = explicit_goal or (
            self.world_width - TILE_SIZE,
            self.world_height - TILE_SIZE,
        )
        self._reset_state()

    def _find_tile(self, name):
        for row_index, row in enumerate(self.tiles):
            for column_index, tile in enumerate(row):
                if tile == name:
                    return column_index * TILE_SIZE, row_index * TILE_SIZE
        return None

    def _reset_state(self):
        if self.start:
            self.x, self.y = self.start
        else:
            self.x, self.y = 16, self.world_height - 32
        self.vx = 0
        self.vy = 0
        self.on_ground = False
        self.done = False
        self.completed = False
        self.last_x = self.x
        self.frames = np.zeros((4, 84, 84), dtype=np.float32)
        self.sprites = sprite_library()

    def reset(self):
        self._reset_state()
        frame = self._render_frame()
        processed = process_frame(frame)
        self.frames = np.concatenate([processed for _ in range(4)], axis=0)
        return self.frames[None, :, :, :].astype(np.float32)

    def _tile_at(self, pixel_x, pixel_y):
        column = int(pixel_x // TILE_SIZE)
        row = int(pixel_y // TILE_SIZE)
        if 0 <= column < self.width and 0 <= row < self.height:
            return self.tiles[row][column]
        return "empty"

    def _overlaps_solid(self, x, y, width=TILE_SIZE, height=TILE_SIZE):
        left = int(np.floor(x))
        right = int(np.ceil(x + width))
        top = int(np.floor(y))
        bottom = int(np.ceil(y + height))
        first_column = max(0, left // TILE_SIZE)
        last_column = min(self.width - 1, (right - 1) // TILE_SIZE)
        first_row = max(0, top // TILE_SIZE)
        last_row = min(self.height - 1, (bottom - 1) // TILE_SIZE)

        for row in range(first_row, last_row + 1):
            for column in range(first_column, last_column + 1):
                if self.tiles[row][column] in SOLID_TILES:
                    tile_left = column * TILE_SIZE
                    tile_right = tile_left + TILE_SIZE
                    tile_top = row * TILE_SIZE
                    tile_bottom = tile_top + TILE_SIZE
                    if (left < tile_right and right > tile_left
                            and top < tile_bottom and bottom > tile_top):
                        return True
        return False

    def _move(self, action):
        buttons = SIMPLE_MOVEMENT[action]
        self.vx = 0
        if "right" in buttons:
            self.vx = 2
        elif "left" in buttons:
            self.vx = -2

        if "A" in buttons and self.on_ground:
            self.vy = -5

        old_x = self.x
        self.x += self.vx
        if self.x < 0 or self.x + TILE_SIZE > self.world_width or self._overlaps_solid(self.x, self.y):
            self.x = old_x

        old_y = self.y
        self.vy = min(7, self.vy + 0.35)
        self.y += self.vy
        self.on_ground = False
        if self._overlaps_solid(self.x, self.y):
            self.y = old_y
            if self.vy > 0:
                self.on_ground = True
            self.vy = 0

        if self.y > self.world_height:
            self.done = True

    def step(self, action):
        self.last_x = self.x
        self._move(action)
        frame = self._render_frame()
        processed = process_frame(frame)
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = processed[0]

        if self.goal and self.has_explicit_goal:
            goal_x, _ = self.goal
            if goal_x <= self.x + TILE_SIZE and self.x <= goal_x + TILE_SIZE:
                self.done = True
                self.completed = True
        elif self.goal and self.x >= self.goal[0]:
            self.done = True
            self.completed = True

        reward = (self.x - self.last_x) / 10.0
        if self.done and self.goal and self.x >= self.goal[0]:
            reward += 50
        info = {
            "flag_get": self.completed,
            "x_pos": int(self.x),
            "y_pos": int(self.y),
        }
        return self.frames[None, :, :, :].astype(np.float32), reward, self.done, info

    def _render_frame(self):
        frame = np.zeros((SCREEN_HEIGHT, SCREEN_WIDTH, 3), dtype=np.uint8)
        camera_x = max(0, min(self.world_width - SCREEN_WIDTH, int(self.x) - 80))
        camera_y = 0

        for row_index, row in enumerate(self.tiles):
            for column_index, tile in enumerate(row):
                x = column_index * TILE_SIZE - camera_x
                y = row_index * TILE_SIZE - camera_y
                if -TILE_SIZE <= x < SCREEN_WIDTH and -TILE_SIZE <= y < SCREEN_HEIGHT:
                    sprite_name = {
                        "ground": "ground",
                        "brick": "brick",
                        "question": "question",
                    }.get(tile)
                    if tile == "pipe":
                        above = row_index > 0 and self.tiles[row_index - 1][column_index] == "pipe"
                        sprite_name = "pipe_body" if above else "pipe_top"
                    if sprite_name:
                        sprite, mask = self.sprites[sprite_name]
                        self._draw_sprite(frame, x, y, sprite, mask)
                    elif tile == "goal":
                        cv2.line(frame, (x + 7, y), (x + 7, y + TILE_SIZE), (255, 255, 255), 2)
                        cv2.rectangle(frame, (x + 7, y), (x + 15, y + 5), (0, 0, 255), -1)

        mario_x = int(self.x - camera_x)
        mario_y = int(self.y - camera_y)
        sprite, mask = self.sprites["mario"]
        self._draw_sprite(frame, mario_x, mario_y, sprite, mask)
        return frame

    def _draw_sprite(self, frame, x, y, sprite, mask):
        source_x1 = max(0, -x)
        source_y1 = max(0, -y)
        source_x2 = min(TILE_SIZE, SCREEN_WIDTH - x)
        source_y2 = min(TILE_SIZE, SCREEN_HEIGHT - y)
        if source_x1 >= source_x2 or source_y1 >= source_y2:
            return
        destination_x1 = max(0, x)
        destination_y1 = max(0, y)
        destination_x2 = destination_x1 + source_x2 - source_x1
        destination_y2 = destination_y1 + source_y2 - source_y1
        sprite_rgb = cv2.cvtColor(sprite, cv2.COLOR_BGR2RGB)
        frame[destination_y1:destination_y2, destination_x1:destination_x2] = cv2.copyTo(
            sprite_rgb[source_y1:source_y2, source_x1:source_x2],
            mask[source_y1:source_y2, source_x1:source_x2],
            frame[destination_y1:destination_y2, destination_x1:destination_x2],
        )

    def render(self):
        return cv2.cvtColor(self._render_frame(), cv2.COLOR_RGB2BGR)

    def close(self):
        cv2.destroyAllWindows()
