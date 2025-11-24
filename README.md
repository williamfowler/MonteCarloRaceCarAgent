# Monte Carlo Racetrack - Homework 2

**Author:** William Fowler
**Course:** COMP 138 - Reinforcement Learning

## Project Overview

This project implements a Monte Carlo reinforcement learning solution for the classic Racetrack problem (Sutton & Barto, Exercise 5.12). The agent learns to navigate various right-turn race tracks from start to finish, avoiding boundaries while maximizing speed.


## Requirements

```
Python 3.12+
numpy
matplotlib
pillow (for GIF generation)
jupyter
```

Can pip install requirements.txt

## Running the Code

### 1. Basic Training and Testing

Open `test.ipynb` and run the cells sequentially:

- **Cells 1-8**: Basic environment and agent testing
- **Cells 9-11**: Original book experiment (single agent on one track)
- **Cells 12+**: Crash penalty comparison experiment (multiple agents, multiple tracks)

### 2. Training a Single Agent

```python
from environment import Environment
from agent import Agent

# Create environment and agent
env = Environment("test_inputs/large_turn.txt")
agent = Agent(epsilon=0.1, gamma=0.9)

# Train for 1000 episodes
episode_rewards = env.run(agent, num_episodes=1000, training=True)

# Visualize results
env.plot_training_rewards(episode_rewards, output_file='training.png')
env.visualize_episode(agent, output_file='trajectory.gif')
```

### Track Format

Tracks are text files with space-separated characters:
- `0` = Boundary
- `1` = Track
- `S` = Starting position
- `F` = Finish line

## Results

All experimental results are documented in `main.pdf`:

1. **Book Experiment**: Agent successfully learns to complete various right-turn tracks
2. **Additional Question**: Comparison of crash penalty effects on learning speed and behavior

### Generated Outputs

- **Training curves**: `reward_curves/*.png` - Show learning progress over 1000 episodes
- **Trajectories**: `trajectories/*.gif` - Animated visualizations of trained agents
