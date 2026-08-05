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
        
    def select_action(self, state):
        if np.random.random() < self.epsilon:
            return self.env.action_space.sample()
        else:
            return self.greedy_action(state)
    
    def greedy_action(self, state):
        return np.argmax(self.q_values[state])
    
    def decay_epsilon(self):
        self.epsilon = max(
            self.minimum_epsilon,
            self.epsilon * self.epsilon_decay
        )
    
    def extract_policy(self):
        return np.argmax(self.q_values, axis=1)
    
    def train(self, number_of_episodes):
        raise NotImplementedError
    
    
class SarsaAgent(TabularAgent):
    def train(self, number_of_episodes):
        for episode in range(number_of_episodes):
            state, info = self.env.reset()
            action = self.select_action(state)
            
            total_reward = 0
            
            while True:
                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info
                ) = self.env.step(action)
                
                total_reward += reward
                
                episode_finished = terminated or truncated
                
                if terminated:
                    next_state = None
                else:
                    next_action = self.select_action(next_state)
                self.update(
                state=state,
                action=action,
                reward=reward,
                next_state=next_state,
                next_action=next_action,
                terminated=terminated,
                )
                if episode_finished:
                    break
                
                state = next_state
                action = next_action
            self.episode_returns.append(total_reward)
            self.decay_epsilon()
        return self.q_values
                    
    def update(
        self,
        state,
        action,
        reward,
        next_state,
        next_action,
        terminated,
    ):
        current_q_value = self.q_values[state, action]
        if terminated:
            target = reward
        else:
            target = (
            reward
            + self.gamma
            * self.q_values[next_state, next_action]
            )
            
        td_error = target - current_q_value
        
        self.q_values[state, action] += self.learning_rate * td_error
        
class QLearning(TabularAgent):
    def update(
            self,
            state,
            action,
            reward,
            next_state,
            terminated,
        ):
        current_q_value = self.q_values[state, action]
        
        if terminated:
            target = reward
        else:
            best_next_q_value = np.max(self.q_values[next_state])
            target = reward + self.gamma * best_next_q_value
            
        td_error = target - current_q_value
        
        self.q_values[state, action] += self.learning_rate * td_error
    
    def train(self, number_of_episodes):
        for episode in range(number_of_episodes):
            state, info = self.env.reset()
            total_reward = 0
            
            while True:
                action = self.select_action(state)
                (
                    next_state,
                    reward,
                    terminated,
                    truncated,
                    info,
                ) = self.env.step(action)
                total_reward += reward
                self.update(
                    state=state,
                    action=action,
                    reward=reward,
                    next_state=next_state,
                    terminated=terminated,
                )
                state = next_state
                if terminated:
                    break
            self.episode_returns.append(total_reward)
            self.decay_epsilon()

        return self.q_values
    
    
env = gym.make("Taxi-v4")

# agent = SarsaAgent(
#     env=env,
#     learning_rate=0.1,
#     gamma=0.95,
#     epsilon=1.0,
#     epsilon_decay=0.9995,
#     minimum_epsilon=0.05,
# )

# agent.train(number_of_episodes=20_000)

# print(agent.q_values.shape)

# policy = agent.extract_policy()

# print(policy.shape)
# print(policy[:20])

agent = QLearning(
    env=env,
    learning_rate=0.1,
    gamma=0.95,
    epsilon=1.0,
    epsilon_decay=0.9995,
    minimum_epsilon=0.05,
)

agent.train(number_of_episodes=20_000)

print(agent.q_values.shape)

policy = agent.extract_policy()

print(policy.shape)
print(policy[:20])