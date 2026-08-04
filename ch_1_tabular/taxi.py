import gymnasium as gym
import numpy as np

class TabularAgent:
    def __init__(
        self,
        env,
        learning_rate=0.1,
        gamma=0.95,
        epsilon=1.0,
        epsilon_decay=0.9995,
        minimum_epsilon=0.05,
    ):
        self.env = env
        
        self.learning_rate = learning_rate
        self.gamma = gamma
        
        self.epsilon = epsilon
        self.epsilon_decay = epsilon_decay
        self.minimum_epsilon = minimum_epsilon
        
        self.number_of_states = self.env.observation_space.n
        self.number_of_actions = self.env.action_space.n
        
        self.q_values = np.zeros(
            (
                self.number_of_states,
                self.number_of_actions
            )
        )
        
        self.episode_returns = []
        
    def select_action(self):
        pass
    
    def greedy_action(self):
        pass
    
    def decay_epsilon(self):
        pass
    
    def extract_policy(self):
        pass
    
    def train(self):
        pass
    
    