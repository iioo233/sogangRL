import gymnasium as gym
from gymnasium import spaces
import numpy as np
import pygame

class RpgGridWorldEnv(gym.Env):
    metadata = {"render_modes": ["human"], "render_fps": 7}
    min_coord = -3
    max_coord = 3
    board_size = max_coord - min_coord + 1
    start_pos = (0, 0)
    level_start = (-3, 3)
    level_end = (3, -3)
    reset_tile = (-3, -3)
    failure_tiles = ((2, 2), (-2, -2))
    coin_positions = (
        (1, 1), (1, 2), (1, 3),
        (2, 1), (2, 3),
        (3, 1), (3, 2), (3, 3),
        (-1, -1), (-1, -2), (-2, -1),
    )
    coin_indices = {pos: index for index, pos in enumerate(coin_positions)}
    moves = ((0, 1), (0, -1), (-1, 0), (1, 0))


    def __init__(self, max_steps=1000, render_mode=None):
        super().__init__()
        self.max_steps = max_steps
        self.render_mode = render_mode
        self.window = None; self.window_closed = False
        if render_mode == "human": self.pygame = pygame
        self.action_space = spaces.Discrete(len(self.moves))
        self.observation_space = spaces.Dict({
            "agent_pos": spaces.MultiBinary(self.board_size ** 2),
            "x_visited": spaces.MultiBinary(1),
            "level_margin": spaces.Box(-max_steps, max_steps, shape=(1,), dtype=np.float32),
            "coins": spaces.MultiBinary(len(self.coin_positions)),
            "remaining_time": spaces.Box(0, 1, shape=(1,), dtype=np.float32),
        })

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.agent_pos = self.start_pos
        self.x_visited = False
        self.level = 0
        self.reset_count = 0
        self.steps = 0
        self.score = 0
        self.coins = np.ones(len(self.coin_positions), dtype=np.int8)
        self.render()
        return self._get_obs(), self._get_info()

    def step(self, action):
        self.steps += 1; reward = 0.0; terminated = False
        x, y = self.agent_pos
        dx, dy = self.moves[action]
        nx, ny = x + dx, y + dy
        if self.min_coord <= nx <= self.max_coord and self.min_coord <= ny <= self.max_coord:
            self.agent_pos = (nx, ny)
            if self.agent_pos in self.failure_tiles: terminated = True
            elif self.agent_pos == self.reset_tile:
                self.coins.fill(1)
                self.reset_count += 1
            elif self.agent_pos == self.level_start:
                self.x_visited = True
            elif self.agent_pos == self.level_end and self.x_visited:
                self.level += 1
                self.x_visited = False
            elif self.agent_pos in self.coin_indices:
                index = self.coin_indices[self.agent_pos]
                if self.coins[index]:
                    self.coins[index] = 0
                    if self.level >= self.reset_count:
                        reward = 1.0
                        self.score += 1

        truncated = self.steps >= self.max_steps and not terminated
        self.render()
        return self._get_obs(), reward, terminated, truncated, self._get_info()

    def render(self):
        if self.render_mode != "human" or self.window_closed:
            return
        pg = self.pygame
        cell = 64
        size = self.board_size * cell
        if self.window is None:
            pg.display.init()
            pg.font.init()
            self.window = pg.display.set_mode((size, size + 48))
            pg.display.set_caption("Coin Grid World")
            self.font = pg.font.Font(None, 25)
        if pg.event.get(pg.QUIT):
            self.close()
            return
        pg.event.pump()

        markers = {pos: "Z" for pos in self.failure_tiles}
        markers.update({self.level_start: "X", self.level_end: "Y", self.reset_tile: "R"})
        self.window.fill("#172332")

        color = {"Z": "#a72f42", "X": "#346381", "Y": "#346381", "R": "#655294"}

        for row, y in enumerate(range(self.max_coord, self.min_coord - 1, -1)):
            for col, x in enumerate(range(self.min_coord, self.max_coord + 1)):
                pos = (x, y)
                tile = pg.Rect(col * cell + 1, row * cell + 1, cell - 2, cell - 2)
                center = tile.center
                marker = markers.get(pos)
                pg.draw.rect(self.window, color.get(marker, "#273d50"), tile, border_radius=5)
                if marker:
                    label = self.font.render(marker, True, "white")
                    self.window.blit(label, (tile.x + 5, tile.y + 5))
                if pos in self.coin_indices and self.coins[self.coin_indices[pos]]:
                    pg.draw.circle(self.window, "#ffd166", center, 10)
                if pos == self.agent_pos:
                    pg.draw.circle(self.window, "#73e2a7", center, 17, 4)
        status = f"Step {self.steps}/{self.max_steps}   Score {self.score}   Agent / coin Lv. {self.level} / {self.reset_count}"
        self.window.blit(self.font.render(status, True, "white"), (12, size + 14))
        pg.display.flip()

    def close(self):
        if self.window is not None:
            self.pygame.display.quit()
            self.pygame.font.quit()
            self.window = None
            self.window_closed = True

    def _get_obs(self):
        x, y = self.agent_pos
        row = self.max_coord - y
        col = x - self.min_coord
        position = np.zeros(self.board_size ** 2, dtype=np.int8)
        position[row * self.board_size + col] = 1
        return {
            "agent_pos": position,
            "x_visited": np.array([self.x_visited], dtype=np.int8),
            "level_margin": np.array([self.level - self.reset_count], dtype=np.float32),
            "coins": self.coins.copy(),
            "remaining_time": np.array(
                [(self.max_steps - self.steps) / self.max_steps], dtype=np.float32,
            ),
        }

    def _get_info(self):
        return {
            "level": self.level,
            "reset_count": self.reset_count,
            "score": self.score,
            "steps": self.steps,
        }
