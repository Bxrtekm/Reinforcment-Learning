class Agent:
    def act(self, obs, greedy=False):
        raise NotImplementedError

    def update(self, obs, action, reward, next_obs, terminated, truncated):
        pass

    def reset(self):
        pass