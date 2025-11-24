"""
Environment for Monte Carlo Racetrack Problem

Manages the racetrack grid, agent state, and episode dynamics.
"""

import random
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from IPython.display import clear_output
import time

# to make indexing the state clearer
X = 0
Y = 1
VX = 2
VY = 3

class Environment:
    """
    Racetrack environment that handles state transitions and rewards.

    The environment manages:
    - Track layout (boundaries, start positions, finish line)
    - Agent state (position and velocity)
    - Physics (velocity updates, collisions, noise)
    - Episode control (initialization, termination)
    """

    def __init__(self, track_file, crash_penalty=-10):
        """
        Initialize the environment from a track file.

        Args:
            track_file: Path to file containing track layout
            crash_penalty: Penalty for hitting boundary (default -10)
        """
        self.t = 0
        # note: this will be indexed [y][x] as opposed to ordering in state which is x,y
        self.track = np.flip(np.genfromtxt(track_file, dtype='U1'), axis=0)
        self.agent_state = self.reset()

        self.reward_normal = -1
        self.reward_boundary = crash_penalty
        self.reward_finish = 0


    def reset(self):
        """
        Reset environment for a new episode.

        Randomly selects a starting position and sets velocity to (0, 0).

        Returns:
            state: Initial state tuple (x, y, vx, vy)
        """
        # print("called reset")
        starting_coords = []
        for coord, elem in np.ndenumerate(self.track):
            if elem == 'S':
                starting_coords.append((coord[1], coord[0]))
        
        starting_coord = random.choice(starting_coords)
        return (starting_coord[0], starting_coord[1], 0, 0)

    # need to return state and action at t - 1, but reward at t
    def step(self, action, apply_noise=True):
        """
        Execute one timestep in the environment.

        Args:
            action: Tuple (ax, ay) representing velocity increment
            apply_noise: If True, apply 10% chance of zero action

        Returns:
            next_state: Resulting state tuple (x, y, vx, vy)
            reward: Reward for this transition (-1 for normal step, -10 for hitting boundary)
            done: Boolean indicating if episode is complete
        """
        if apply_noise == True and random.random() < 0.1:
            action = (0, 0)

        next_vel = (self.agent_state[VX] + action[X], self.agent_state[VY] + action[Y])

        # clamp velocity if not at the start
        next_vel = self._clamp_velocity(next_vel[X], 
                                        next_vel[Y], 
                                        self.track[self.agent_state[Y]][self.agent_state[X]] == 'S')

        next_pos = (self.agent_state[X] + next_vel[X], self.agent_state[Y] + next_vel[Y])
        
        # get next step reward received from taking current action at current state
        match(self._check_collision(next_pos)):
            case "boundary":
                # print("hit boundary") # testing
                to_return = (self.agent_state, self.reward_boundary, False)
                self.agent_state = self.reset()
            case "finish":
                # print("hit finish") # testing
                to_return = (self.agent_state, self.reward_finish, True)
                self.agent_state = self.reset()
            case "none":
                to_return = (self.agent_state, self.reward_normal, False)
                self.agent_state = (next_pos[X], next_pos[Y], next_vel[X], next_vel[Y])

        self.t += 1
        # print(to_return)
        return to_return


    def _check_collision(self, new_pos):
        """
        Check if path from old_pos to new_pos crosses track boundary.

        Args:
            new_pos: Tuple (x, y) of ending position

        Returns:
            collision_type: 'none', 'boundary', or 'finish'
        """
        # check if in bounds 
        if 0 <= new_pos[X] < self.track.shape[1] and \
           0 <= new_pos[Y] < self.track.shape[0]:
            if self.track[new_pos[Y]][new_pos[X]] == '0':
                return "boundary"
            elif self.track[new_pos[Y]][new_pos[X]] =='F':
                return "finish"
            else:
                return "none"
        else:
            # check if to the right of finish by going five spots to the left
            result = "boundary"
            if 0 <= new_pos[Y] < self.track.shape[0]:
                for i in range(1, 6):
                    check_x = new_pos[X] - i
                    if 0 <= check_x < self.track.shape[1] and self.track[new_pos[Y]][check_x] == 'F':
                        result = "finish"
                        break
            return result



    def _clamp_velocity(self, vx, vy, at_start):
        """
        Clamp velocity to valid range [0, 5) and enforce non-zero constraint.

        Args:
            vx: Horizontal velocity component
            vy: Vertical velocity component
            at_start: If True, allow (0, 0) velocity

        Returns:
            clamped_vx, clamped_vy: Valid velocity components
        """
        vx = max(0, vx)
        vy = max(0, vy)
        vx = min(4, vx)
        vy = min(4, vy)

        if vx == 0 and vy == 0:
            if at_start:
                return (vx, vy)
            else:
                return (0, 1)
        
        return (vx, vy)


    def plot_training_rewards(self, episode_rewards, output_file='training_rewards.png'):
        """
        Plot normalized accumulated reward over training episodes.

        Args:
            episode_rewards: List of total rewards for each episode
            output_file: Path to save the plot (default 'training_rewards.png')
        """
        fig, ax = plt.subplots(figsize=(12, 6))

        # Normalize rewards: min -> 0, max -> 1
        min_reward = min(episode_rewards)
        max_reward = max(episode_rewards)

        if max_reward == min_reward:
            normalized_rewards = [0.5] * len(episode_rewards)
        else:
            normalized_rewards = [(r - min_reward) / (max_reward - min_reward) for r in episode_rewards]

        episodes = list(range(1, len(episode_rewards) + 1))
        ax.plot(episodes, normalized_rewards, 'b-', linewidth=1, alpha=0.3, label='Normalized Episode Reward')

        # Add moving average for smoother trend
        if len(normalized_rewards) >= 10:
            window_size = min(50, len(normalized_rewards) // 10)
            moving_avg = []
            for i in range(len(normalized_rewards)):
                start_idx = max(0, i - window_size + 1)
                moving_avg.append(np.mean(normalized_rewards[start_idx:i+1]))
            ax.plot(episodes, moving_avg, 'r-', linewidth=2, label=f'Moving Average (window={window_size})')

        ax.set_xlabel('Episode', fontsize=12)
        ax.set_ylabel('Normalized Reward (0=worst, 1=best)', fontsize=12)
        ax.set_title('Training Progress: Normalized Reward per Episode', fontsize=14, fontweight='bold')
        ax.set_ylim(-0.05, 1.05)
        ax.legend()
        ax.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.savefig(output_file, dpi=150)
        plt.close(fig)

        print(f"\nTraining plot saved to: {output_file}")
        print(f"Reward range: [{min_reward}, {max_reward}]")
        print(f"Final 10 episode average reward: {np.mean(episode_rewards[-10:]):.2f}")


    def run(self, agent, num_episodes=1, training=True):
        """
        Run episodes.

        Args:
            agent: Agent object with get_action and update_rewards methods
            num_episodes: Number of episodes to run

        Returns:
            episode_rewards: List of total accumulated reward for each episode
        """
        episode_rewards = []

        for _ in range(num_episodes):
            episode_history = []
            episode_reward = 0
            done = False
            while not done:
                action = agent.get_action(self.agent_state, training)
                (state, reward, done) = self.step(action)
                episode_history.append((state, action, reward))
                episode_reward += reward

            agent.update_rewards(episode_history)
            episode_rewards.append(episode_reward)

        return episode_rewards


    def visualize_episode(self, agent, output_file='trajectory.gif', fps=5, apply_noise=False):
        """
        Visualize agent navigating the track and save as animated GIF.

        Args:
            agent: Trained agent object with get_action method
            output_file: Path to save the GIF (default 'trajectory.gif')
            fps: Frames per second for the animation (default 5)
            apply_noise: If True, apply 10% action noise during visualization
        """
        from matplotlib.animation import PillowWriter

        # Create numeric grid for visualization
        track_numeric = self._track_to_numeric()

        # Define colormap: boundary (0) = black, track (1) = white, start (2) = green, finish (3) = red
        cmap = ListedColormap(['black', 'white', 'green', 'red'])

        # Run episode to collect trajectory
        trajectory = []
        velocities = []
        rewards_at_step = []
        total_reward = 0
        steps = 0

        done = False
        self.agent_state = self.reset()

        last_action = None
        while not done:
            trajectory.append((self.agent_state[X], self.agent_state[Y]))
            velocities.append((self.agent_state[VX], self.agent_state[VY]))

            action = agent.get_action(self.agent_state, training=False)
            last_action = action
            _, reward, done = self.step(action, apply_noise=apply_noise)

            total_reward += reward
            rewards_at_step.append(total_reward)
            steps += 1

            if steps > 1000:
                print("Episode exceeded 1000 steps - terminating")
                break

        # Calculate final state at time T (before reset) using last action
        if last_action is not None and done:
            last_state = trajectory[-1]
            last_vel = velocities[-1]

            # Calculate final velocity
            final_vx = last_vel[0] + last_action[0]
            final_vy = last_vel[1] + last_action[1]
            final_vx = max(0, min(4, final_vx))
            final_vy = max(0, min(4, final_vy))

            # Calculate final position
            final_x = last_state[0] + final_vx
            final_y = last_state[1] + final_vy

            trajectory.append((final_x, final_y))
            velocities.append((final_vx, final_vy))
            rewards_at_step.append(total_reward)

        # Limit animation frames if episode was too long
        max_frames = 100
        if len(trajectory) > max_frames:
            print(f"Warning: Episode had {len(trajectory)} steps. Animating only first {max_frames} frames.")
            trajectory = trajectory[:max_frames]
            velocities = velocities[:max_frames]
            rewards_at_step = rewards_at_step[:max_frames]

        # Create animation
        fig, ax = plt.subplots(figsize=(10, 8))
        writer = PillowWriter(fps=fps)

        with writer.saving(fig, output_file, dpi=100):
            # Animate each step
            for i in range(len(trajectory)):
                ax.clear()
                ax.imshow(track_numeric, cmap=cmap, origin='lower', interpolation='nearest')

                # Plot trajectory up to current step
                if i > 0:
                    traj_x = [pos[0] for pos in trajectory[:i+1]]
                    traj_y = [pos[1] for pos in trajectory[:i+1]]
                    ax.plot(traj_x, traj_y, 'b-', linewidth=2, alpha=0.6, label='Trajectory')

                # Plot current agent position
                ax.plot(trajectory[i][0], trajectory[i][1], 'o',
                       color='cyan', markersize=15, markeredgecolor='blue',
                       markeredgewidth=2, label='Agent')

                # Add velocity vector
                if velocities[i][0] != 0 or velocities[i][1] != 0:
                    ax.arrow(trajectory[i][0], trajectory[i][1],
                            velocities[i][0] * 0.3, velocities[i][1] * 0.3,
                            head_width=0.3, head_length=0.2, fc='yellow', ec='orange', linewidth=2)

                # Display info
                ax.set_title(f'Step: {i} | Velocity: ({velocities[i][0]}, {velocities[i][1]}) | Total Reward: {rewards_at_step[i]}',
                            fontsize=14, fontweight='bold')
                ax.set_xlabel('X Position', fontsize=12)
                ax.set_ylabel('Y Position', fontsize=12)
                ax.legend(loc='upper right')
                ax.grid(True, alpha=0.3)

                writer.grab_frame()

            # Final frame with completion message
            ax.clear()
            ax.imshow(track_numeric, cmap=cmap, origin='lower', interpolation='nearest')

            traj_x = [pos[0] for pos in trajectory]
            traj_y = [pos[1] for pos in trajectory]
            ax.plot(traj_x, traj_y, 'b-', linewidth=2, alpha=0.6, label='Trajectory')

            ax.plot(trajectory[-1][0], trajectory[-1][1], 'o',
                   color='cyan', markersize=15, markeredgecolor='blue',
                   markeredgewidth=2, label='Final Position')

            ax.set_title(f'Episode Complete! | Steps: {steps} | Total Reward: {total_reward}',
                        fontsize=14, fontweight='bold', color='green')
            ax.set_xlabel('X Position', fontsize=12)
            ax.set_ylabel('Y Position', fontsize=12)
            ax.legend(loc='upper right')
            ax.grid(True, alpha=0.3)

            # Hold final frame for 2 seconds
            for _ in range(fps * 2):
                writer.grab_frame()

        plt.close(fig)

        print(f"\nAnimation saved to: {output_file}")
        print(f"Episode Summary:")
        print(f"  Steps taken: {steps}")
        print(f"  Total reward: {total_reward}")
        print(f"  Final position: ({trajectory[-1][0]}, {trajectory[-1][1]})")

        return steps, total_reward

    def _track_to_numeric(self):
        """
        Convert track from character representation to numeric for visualization.

        Returns:
            numpy array with: 0 = boundary, 1 = track, 2 = start, 3 = finish
        """
        numeric_track = np.zeros(self.track.shape)

        for coord, elem in np.ndenumerate(self.track):
            if elem == '0':
                numeric_track[coord] = 0  # boundary - black
            elif elem == '1':
                numeric_track[coord] = 1  # track - white
            elif elem == 'S':
                numeric_track[coord] = 2  # start - green
            elif elem == 'F':
                numeric_track[coord] = 3  # finish - red

        return numeric_track

    def print_grid(self, agent_pos=None):
        """
        Print visual representation of track with optional agent position.

        Args:
            agent_pos: Tuple (x, y) of agent position to highlight, or None
        """
        if agent_pos is None:
            agent_pos = (self.agent_state[X], self.agent_state[Y])

        # do the unflipping
        track_unflipped = np.flip(self.track, axis=0)
        flipped_agent_pos = (agent_pos[X], self.track.shape[0] - agent_pos[Y] - 1)

        # testing
        # print(agent_pos)
        # print(flipped_agent_pos)

        for y, row in enumerate(track_unflipped):
            row_str = []
            for x, cell in enumerate(row):
                if (x, y) == flipped_agent_pos:
                    row_str.append('A')
                else:
                    row_str.append(cell)
            print(' '.join(row_str))
