#Movement, collisions and camera for a level drawn in the editor

from functools import lru_cache
from math import ceil, floor

import cv2
import numpy as np

from src.env import SIMPLE_MOVEMENT, game, process_frame
from src.level import GRID_COLUMNS, GRID_ROWS, TILE_SIZE, load_level


SCREEN_WIDTH = 256
SCREEN_HEIGHT = 240
SOLID_TILES = {"ground", "brick", "question", "pipe"}


@lru_cache(maxsize=1)
def sprite_library():
    env = game(1, 1, SIMPLE_MOVEMENT)
    try:
        env.reset()
        initial = env.screen.copy()
        for _ in range(200):
            if env.step(2)[2]:
                break
        later = env.screen.copy()
    finally:
        env.close()

    def crop(screen, x, y):
        return screen[y:y + TILE_SIZE, x:x + TILE_SIZE].copy()

    return {
        "sky": initial[0, 0],
        "mario": crop(initial, 40, 176),
        "ground": crop(initial, 0, 208),
        "question": crop(later, 112, 144),
        "brick": crop(later, 128, 144),
        "pipe_top": crop(later, 224, 176),
        "pipe_body": crop(later, 224, 192),
    }


class CustomLevelEnv:
    def __init__(self, level_path):
        self.tiles = load_level(level_path)["tiles"]
        self.world_width = GRID_COLUMNS * TILE_SIZE
        self.world_height = GRID_ROWS * TILE_SIZE
        self.start = self._find_tile("start") or (TILE_SIZE, self.world_height - 2 * TILE_SIZE)
        self.goal = self._find_tile("goal")
        self.sprites = sprite_library()
        self.background = self._draw_level()
        self.reset()

    def _find_tile(self, name):
        for row, tiles in enumerate(self.tiles):
            if name in tiles:
                return tiles.index(name) * TILE_SIZE, row * TILE_SIZE
        return None

    def reset(self):
        self.x, self.y = self.start
        self.vy = 0
        self.on_ground = False
        self.done = False
        self.completed = False
        self.frame = self._render_frame()
        self.frames = np.repeat(process_frame(self.frame), 4, axis=0)
        return self.frames[None].copy()

    def _overlaps_solid(self, x, y):
        left = max(0, floor(x / TILE_SIZE))
        right = min(GRID_COLUMNS, ceil((x + TILE_SIZE) / TILE_SIZE))
        top = max(0, floor(y / TILE_SIZE))
        bottom = min(GRID_ROWS, ceil((y + TILE_SIZE) / TILE_SIZE))
        for row in range(top, bottom):
            for column in range(left, right):
                if self.tiles[row][column] in SOLID_TILES:
                    return True
        return False

    def _move(self, action):
        buttons = SIMPLE_MOVEMENT[action]
        next_x = self.x
        if "right" in buttons:
            next_x += 2
        elif "left" in buttons:
            next_x -= 2

        if 0 <= next_x <= self.world_width - TILE_SIZE and not self._overlaps_solid(next_x, self.y):
            self.x = next_x

        if "A" in buttons and self.on_ground:
            self.vy = -5
        self.vy = min(7, self.vy + 0.35)
        next_y = self.y + self.vy
        self.on_ground = False
        if self._overlaps_solid(self.x, next_y):
            self.on_ground = self.vy > 0
            self.vy = 0
        else:
            self.y = next_y

    def step(self, action):
        old_x = self.x
        self._move(action)
        self.frame = self._render_frame()
        self.frames[:-1] = self.frames[1:]
        self.frames[-1] = process_frame(self.frame)[0]

        if self.goal:
            goal_x = self.goal[0]
            self.completed = abs(self.x - goal_x) <= TILE_SIZE
        else:
            goal_x = self.world_width - TILE_SIZE
            self.completed = self.x >= goal_x

        self.done = self.completed or self.y > self.world_height
        reward = (self.x - old_x) / 10
        if self.done and self.x >= goal_x:
            reward += 50
        info = {"flag_get": self.completed, "x_pos": int(self.x), "y_pos": int(self.y)}
        return self.frames[None].copy(), reward, self.done, info

    def _draw_level(self):
        background = np.zeros((self.world_height, self.world_width, 3), dtype=np.uint8)
        for row, tiles in enumerate(self.tiles):
            for column, tile in enumerate(tiles):
                x, y = column * TILE_SIZE, row * TILE_SIZE
                if tile == "goal":
                    cv2.line(background, (x + 7, y), (x + 7, y + TILE_SIZE), (255, 255, 255), 2)
                    cv2.rectangle(background, (x + 7, y), (x + 15, y + 5), (0, 0, 255), -1)
                elif tile in SOLID_TILES:
                    if tile == "pipe":
                        above = row > 0 and self.tiles[row - 1][column] == "pipe"
                        tile = "pipe_body" if above else "pipe_top"
                    self._draw_sprite(background, x, y, tile)
        return background

    def _draw_sprite(self, image, x, y, name):
        top = max(0, -y)
        bottom = min(TILE_SIZE, len(image) - y)
        if top >= bottom:
            return
        sprite = self.sprites[name][top:bottom]
        area = image[y + top:y + bottom, x:x + TILE_SIZE]
        if name == "ground":
            area[:] = sprite
        else:
            visible = np.any(sprite != self.sprites["sky"], axis=2)
            area[visible] = sprite[visible]

    def _render_frame(self):
        camera = max(0, min(int(self.x) - 80, self.world_width - SCREEN_WIDTH))
        frame = self.background[:, camera:camera + SCREEN_WIDTH].copy()
        self._draw_sprite(frame, int(self.x) - camera, int(self.y), "mario")
        return frame

    def render(self):
        return cv2.cvtColor(self.frame, cv2.COLOR_RGB2BGR)

    def close(self):
        cv2.destroyAllWindows()
