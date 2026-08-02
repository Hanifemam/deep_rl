import gymnasium as gym
import numpy as np

env = gym.make("Taxi-v4")

n_observation_states = env.observation_space.n
n_action = env.action_space.n

values = np.zeros(n_observation_states)
transition_model = env.unwrapped.P

print(type(transition_model))