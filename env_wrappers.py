import gym
import numpy as np

class CustomCarRacing(gym.Wrapper):
    def __init__(self, env):
        super(CustomCarRacing, self).__init__(env)

    def step(self, action):
        obs, reward, done, info = self.env.step(action)
        if np.mean(obs[:, :, 1]) > 180:
            reward -= 0.1
        return obs, reward, done, info
