"""
Agent for Monte Carlo Racetrack Problem

This agent learns an optimal policy using first-visit Monte Carlo control
with epsilon-greedy exploration.
"""
import numpy as np
import random

action_space = [(0,0), (1,0), (0,1), (1,1), (-1,0), (0,-1), (-1,-1), (1,-1), (-1,1)]

class Agent:
    """
    Monte Carlo agent that learns state-action values Q(s,a) through episodes.

    The agent is stateless - it only maintains Q-values and returns history.
    The environment manages the actual state (position and velocity).
    """

    def __init__(self, epsilon=0.1, gamma=0.9):
        """
        Initialize the Monte Carlo agent.

        Args:
            epsilon: Probability of taking random action during training
            gamma: Discount factor for future rewards
        """
        self.epsilon = epsilon
        self.gamma = gamma
        self.Q = dict()
        self.reward = dict()

    def get_action(self, state, training=True):
        """
        Select an action using epsilon-greedy policy.

        Args:
            state: Current state tuple (x, y, vx, vy)
            training: If True, use epsilon-greedy; if False, use pure greedy

        Returns:
            action: Tuple (ax, ay) representing velocity increment
        """
        # keep state the same, vary action to find highest Q(s,a)
        # we want to choose at random if there are ties
        curr_max = self.Q.get((state, action_space[0]), 0)
        best_action = [action_space[0]]
        for action in action_space[1:]:
            Q_sa = self.Q.get((state, action), 0)
            if Q_sa > curr_max:
                curr_max = Q_sa
                best_action = [action]
            elif Q_sa == curr_max:
                best_action.append(action)

        if training and random.random() < self.epsilon:
            return random.choice(action_space)
        else:
            return random.choice(best_action)

    def update_rewards(self, episode_history):
        """
        Update Q-values using first-visit Monte Carlo after episode completes.

        Args:
            episode_history: List of (state, action, reward) tuples from the episode
        """
        if episode_history is None:
            pass
        # iterate backwards through the episode history
        # implement first-visit MC
        G = 0
        visited = []
        for timestep in episode_history[::-1]:
            (state, action, reward) = timestep
            G = self.gamma * G + reward

            if (state, action) not in visited:
                visited.append((state, action))
                self.reward[(state, action)] = self.reward.get((state, action), []) + [G]
                rewards = self.reward.get((state, action), [])
                if len(rewards) == 0:
                    self.Q[(state, action)] = 0
                else:
                    self.Q[(state, action)] = np.mean(rewards)


    # TODO: used for testing; remove later
    def print_variables(self):
        print("self.Q")
        print(self.Q)
        print("self.reward")
        print(self.reward)