import numpy as np
from .base import Agent


class RandomAgent(Agent):
    def __init__(self, n_actions=4, seed=None):
        self.n_actions = n_actions
        self.rng = np.random.default_rng(seed)

    def act(self, obs, greedy=False):
        return int(self.rng.integers(self.n_actions))