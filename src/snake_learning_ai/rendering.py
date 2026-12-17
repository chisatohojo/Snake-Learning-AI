"""Draw the grid and HUD from game state without advancing it."""

import os

import numpy as np
from gymnasium.error import DependencyNotInstalled

from .game import DIRECTIONS, EMPTY, FOOD, HEAD, GameConfig

CELL = 24
MARGIN = 24
BOARD_TOP = 120
BACKGROUND = (12, 18, 23)
PANEL = (20, 30, 37)
GRID = ((25, 39, 46), (27, 43, 50))
BORDER = (55, 76, 86)
TEXT = (234, 243, 239)
SECONDARY = (160, 181, 188)
MINT = (126, 239, 189)
TEAL = (50, 171, 136)
CORAL = (250, 113, 117)
STATUS = {
    None: ("PLAYING", MINT),
    "wall_collision": ("WALL COLLISION", CORAL),
    "self_collision": ("SELF COLLISION", CORAL),
    "board_filled": ("BOARD CLEARED", MINT),
    "no_food_limit": ("OUT OF STEPS", (249, 194, 114)),
}


class SnakeRenderer:
    def __init__(self, config: GameConfig, mode: str) -> None:
        os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
        try:
            import pygame
        except ModuleNotFoundError as error:
            if error.name != "pygame":
                raise
            raise DependencyNotInstalled('Install rendering with pip install ".[render]"') from error

        self.pg = pygame
        self.mode = mode
        self.board_width = config.width * CELL
        self.board_height = config.height * CELL
        width = max(480, self.board_width + 2 * MARGIN)
        height = BOARD_TOP + self.board_height + MARGIN
        self.board_left = (width - self.board_width) // 2
        self.base = pygame.Surface((width, height), depth=32)
        self.surface = self.base.copy()

        pygame.font.init()
        self.title_font = pygame.font.Font(None, 32)
        self.value_font = pygame.font.Font(None, 27)
        self.label_font = pygame.font.Font(None, 17)
        self.screen = None
        if mode == "human":
            pygame.display.init()
            self.screen = pygame.display.set_mode((width, height))
            pygame.display.set_caption("Snake Grid")

        self.base.fill(BACKGROUND)
        self.base.blit(self.title_font.render("Snake Grid", True, TEXT), (MARGIN, 20))
        board_box = pygame.Rect(self.board_left, BOARD_TOP, self.board_width, self.board_height)
        pygame.draw.rect(self.base, BORDER, board_box.inflate(4, 4), border_radius=3)
        for y in range(config.height):
            for x in range(config.width):
                pygame.draw.rect(self.base, GRID[(x + y) % 2], self._cell(x, y))

        self.stat_width = (width - 2 * MARGIN - 3 * 8) // 4
        for index, label in enumerate(("SCORE", "LENGTH", "OCCUPANCY", "STEPS")):
            left = MARGIN + index * (self.stat_width + 8)
            pygame.draw.rect(self.base, PANEL, (left, 53, self.stat_width, 52), border_radius=8)
            self.base.blit(self.label_font.render(label, True, SECONDARY), (left + 10, 60))

    def _cell(self, x: int, y: int):
        return self.pg.Rect(self.board_left + x * CELL, BOARD_TOP + y * CELL, CELL, CELL)

    def draw(self, board: np.ndarray, direction: int, info: dict) -> np.ndarray | None:
        pg = self.pg
        self.surface.blit(self.base, (0, 0))
        values = (info["food_eaten"], info["length"], f'{info["occupancy"]:.2%}', info["steps"])
        for index, value in enumerate(values):
            left = MARGIN + index * (self.stat_width + 8)
            self.surface.blit(self.value_font.render(str(value), True, TEXT), (left + 10, 76))
        label, color = STATUS[info["end_reason"]]
        status = self.label_font.render(label, True, color)
        self.surface.blit(status, (self.surface.get_width() - MARGIN - status.get_width(), 28))

        for y, x in np.argwhere(board != EMPTY):
            rect = self._cell(int(x), int(y))
            cell = board[y, x]
            if cell == FOOD:
                pg.draw.circle(self.surface, CORAL, rect.center, 7)
                pg.draw.line(self.surface, MINT, (rect.centerx, rect.centery - 7),
                             (rect.centerx + 4, rect.centery - 10), 2)
            elif cell == HEAD:
                pg.draw.rect(self.surface, MINT, rect.inflate(-3, -3), border_radius=6)
                dx, dy = DIRECTIONS[direction]
                for side in (-1, 1):
                    eye = (rect.centerx + 4 * dx - 4 * side * dy,
                           rect.centery + 4 * dy + 4 * side * dx)
                    pg.draw.circle(self.surface, BACKGROUND, eye, 2)
            else:
                pg.draw.rect(self.surface, TEAL, rect.inflate(-4, -4), border_radius=5)

        if self.screen is not None:
            self.screen.blit(self.surface, (0, 0))
            pg.display.flip()
            pg.event.pump()
            return None
        return pg.surfarray.array3d(self.surface).transpose(1, 0, 2).copy()

    def close(self) -> None:
        if self.screen is not None:
            self.pg.display.quit()
            self.screen = None
