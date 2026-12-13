from __future__ import annotations

from dataclasses import dataclass, field

import gymnasium as gym
import numpy as np
from gymnasium import spaces

from courier.maps import MapSpec

"""
+X---->
Y       oś X rośnie w prawo natomiast
|       oś Y rośnie w dół, z tego względu
|       ruch w górę to (0, -1) a w dół
V       to (0, 1)

"""
#akcje:     góra        dół         lewo       prawo
ACTIONS = {0: (0, -1), 1: (0, 1), 2: (-1, 0), 3: (1, 0)}
ACTION_NAMES = ["góra", "dół", "lewo", "prawo"]


@dataclass
class Rewards:
    step: float = -0.01
    cell: float = 1.0
    gate: float = 2.0
    goal: float = 10.0
    fail: float = -10.0
    timeout: float = 0.0

@dataclass
class StepResult:
    state: tuple
    reward: float
    terminated: bool
    outcome: str | None  # "goal" / "trap" / "battery" / None ("timeout" ustawia step())
    events: list = field(default_factory=list)

class CourierEnv(gym.Env):
    metadata = {"render_modes": ["ansi", "human"], "render_fps": 4}

    @classmethod
    def from_spec(
        cls,
        spec: MapSpec,
        rewards: Rewards | None = None,
        render_mode: str | None = None,
    ) -> CourierEnv:
        """Tworzy środowisko z parametrami zapisanymi w specyfikacji mapy."""
        return cls(
            rows=spec.rows,
            battery_max=spec.battery_max,
            cells_required=spec.cells_required,
            max_steps=spec.max_steps,
            rewards=rewards,
            render_mode=render_mode,
        )

    def __init__(
        self,
        rows: list[str],
        battery_max: int = 20,
        cells_required: int | None = None,
        max_steps: int = 200,
        rewards: Rewards | None = None,
        render_mode: str | None = None,
    ):
        #Sprawdzanie prostokątności mapy
        if not rows or not rows[0]:
            raise ValueError("Mapa nie może być pusta")
        self.rows = [list(r) for r in rows]
        self.H, self.W = len(rows), len(rows[0])
        if any(len(r) != self.W for r in rows):
            raise ValueError("Mapa musi być prostokątna")

        #Sprawdzanie zawartości mapy (pola startowe, brama)
        # S, X i G zbieramy do list, żeby po pętli wykryć zarówno brak,
        # jak i duplikaty.
        starts: list[tuple[int, int]] = []
        goals: list[tuple[int, int]] = []
        gates: list[tuple[int, int]] = []
        self.cells: list[tuple[int, int]] = []
        for y, row in enumerate(self.rows):
            for x, ch in enumerate(row):
                if ch == "S":
                    starts.append((x, y))
                elif ch == "X":
                    goals.append((x, y))
                elif ch == "E":
                    self.cells.append((x, y))
                elif ch == "G":
                    gates.append((x, y))
                elif ch not in "#.DT":
                    raise ValueError(f"Nieznany znak '{ch}' na ({x},{y})")

        if not starts:
            raise ValueError("Brak pola startowego 'S'")
        if len(starts) > 1:
            raise ValueError(f"Mapa ma {len(starts)} pola startowe 'S', dozwolone jedno")
        if not goals:
            raise ValueError("Brak pola celu 'X'")
        if len(goals) > 1:
            raise ValueError(f"Mapa ma {len(goals)} pola celu 'X', dozwolone jedno")
        if len(gates) > 1:
            raise ValueError(f"Mapa ma {len(gates)} bramy 'G', dozwolona najwyżej jedna")

        self.start = starts[0]
        self.goal = goals[0]
        self.gate = gates[0] if gates else None
        self.has_gate = self.gate is not None
        self.cell_index = {pos: i for i, pos in enumerate(self.cells)}

        # Reguła bramy z raportu: brak bramy -> N = 0; brama -> 1 <= N <= M.
        self.M = len(self.cells)
        if self.has_gate:
            self.N = self.M if cells_required is None else cells_required
            if not 1 <= self.N <= self.M:
                raise ValueError(
                    f"Mapa z bramą wymaga 1 <= cells_required <= M (M={self.M}), "
                    f"podano {self.N}"
                )
        else:
            self.N = 0 if cells_required is None else cells_required
            if self.N != 0:
                raise ValueError(
                    f"Mapa bez bramy wymaga cells_required = 0, podano {self.N}"
                )
        self.B = battery_max
        self.max_steps = max_steps
        self.R = rewards or Rewards()
        self.render_mode = render_mode

        self.action_space = spaces.Discrete(4)
        self.observation_space = spaces.MultiDiscrete(
            [self.W, self.H, self.B + 1] + [2] * self.M
        )

        self.state: tuple | None = None
        self.steps = 0
        self.charges = 0

    def cell_at(self, x: int, y: int) -> str:
        """Znak mapy na polu (x, y); wiersz listy to y, kolumna to x."""
        return self.rows[y][x]

    def gate_open(self, mask: int) -> bool:
        """Brama otwarta, gdy zebrano co najmniej N ogniw (przy N = 0 zawsze)."""
        return bin(mask).count("1") >= self.N

    def transition(self, state: tuple, action: int) -> StepResult:
        x, y, b, mask = state
        dx, dy = ACTIONS[int(action)]
        nx, ny = x + dx, y + dy
        events = []

        target = self.cell_at(nx, ny) if 0 <= nx < self.W and 0 <= ny < self.H else "#"
        if target == "#" or (target == "G" and not self.gate_open(mask)):
            nx, ny = x, y
            events.append("bump")

        b -= 1
        reward = self.R.step

        if (nx, ny) in self.cell_index:
            bit = 1 << self.cell_index[(nx, ny)]
            if not mask & bit:
                was_open = self.gate_open(mask)
                mask |= bit
                reward += self.R.cell
                events.append("cell")
                if self.has_gate and not was_open and self.gate_open(mask):
                    reward += self.R.gate
                    events.append("gate")

        tile = self.cell_at(nx, ny)
        if tile == "D":
            b = self.B
            events.append("charge")

        outcome = None
        if tile == "T":
            outcome, reward = "trap", reward + self.R.fail
        elif tile == "X":
            outcome, reward = "goal", reward + self.R.goal
        elif b <= 0:
            b, outcome, reward = 0, "battery", reward + self.R.fail

        return StepResult((nx, ny, b, mask), reward, outcome is not None, outcome, events)
    
    def _obs(self) -> np.ndarray:
        x, y, b, mask = self.state
        bits = [(mask >> i) & 1 for i in range(self.M)]
        return np.array([x, y, b, *bits], dtype=np.int64)

    def _info(self, outcome=None, events=None) -> dict:
        return {
            "state": self.state,
            "steps": self.steps,
            "charges": self.charges,
            "cells": bin(self.state[3]).count("1"),
            "gate_open": self.gate_open(self.state[3]),
            "outcome": outcome,
            "events": events or [],
        }

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        self.state = (*self.start, self.B, 0)
        self.steps = 0
        self.charges = 0
        if self.render_mode == "human":
            self.render()
        return self._obs(), self._info()

    def step(self, action):
        assert self.state is not None, "Wywołaj reset() przed step()"
        res = self.transition(self.state, action)
        self.state = res.state
        self.steps += 1
        if "charge" in res.events:
            self.charges += 1

        reward, outcome = res.reward, res.outcome
        truncated = not res.terminated and self.steps >= self.max_steps
        if truncated:
            reward += self.R.timeout
            outcome = "timeout"

        if self.render_mode == "human":
            self.render()
        return self._obs(), reward, res.terminated, truncated, self._info(outcome, res.events)

    def render(self):
        x, y, b, mask = self.state
        grid = [row[:] for row in self.rows]
        for (cx, cy), i in self.cell_index.items():
            if mask >> i & 1:
                grid[cy][cx] = "."
        if self.gate_open(mask):
            grid = [["/" if ch == "G" else ch for ch in row] for row in grid]
        grid[self.start[1]][self.start[0]] = "." if (x, y) != self.start else grid[y][x]
        grid[y][x] = "@"
        text = "\n".join("".join(r) for r in grid)
        text += f"\nkrok {self.steps}/{self.max_steps}  bateria {b}/{self.B}  ogniwa {bin(mask).count('1')}/{self.N}"
        if self.render_mode == "human":
            print(text + "\n")
            return None  # konwencja Gymnasium: tryb human tylko rysuje
        return text