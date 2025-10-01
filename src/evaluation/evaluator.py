"""
Evaluation utilities for the DQN agent.
This module provides evaluation functionality and video generation.
"""

import os
from typing import List, Optional, Tuple

import gymnasium as gym
import imageio
import jax
import matplotlib.pyplot as plt
import numpy as np

from ..dqn.agent import DQNAgent


class DQNEvaluator:
    """
    Evaluator class for the DQN agent.
    
    This class handles evaluation of trained agents and generates
    videos of their performance.
    """
    
    def __init__(self, env_name: str, agent: DQNAgent):
        """
        Initialize the evaluator.
        
        Args:
            env_name: Name of the environment
            agent: Trained DQN agent
        """
        self.env_name = env_name
        self.agent = agent
    
    def evaluate_episode(self, env: gym.Env, max_steps: int = 1000, 
                        render: bool = False, record: bool = False) -> Tuple[float, int, List[np.ndarray]]:
        """
        Evaluate the agent for one episode.
        
        Args:
            env: Environment to evaluate in
            max_steps: Maximum steps per episode
            render: Whether to render the environment
            record: Whether to record frames for video
            
        Returns:
            Tuple of (total_reward, episode_length, frames)
        """
        state, _ = env.reset()
        total_reward = 0.0
        episode_length = 0
        frames = []
        
        for step in range(max_steps):
            if render:
                env.render()
            
            if record:
                # Capture frame for video
                frame = env.render()
                if frame is not None:
                    frames.append(frame)
            
            # Get action (no exploration during evaluation)
            action = self.agent.get_action(state, training=False)
            
            # Take action
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Update metrics
            state = next_state
            total_reward += reward
            episode_length += 1
            
            if done:
                break
        
        return total_reward, episode_length, frames
    
    def evaluate(self, num_episodes: int = 10, max_steps: int = 1000, 
                 render: bool = False) -> Tuple[float, float, List[float], List[int]]:
        """
        Evaluate the agent for multiple episodes.
        
        Args:
            num_episodes: Number of episodes to evaluate
            max_steps: Maximum steps per episode
            render: Whether to render the environment
            
        Returns:
            Tuple of (mean_reward, mean_length, rewards, lengths)
        """
        env = gym.make(self.env_name, render_mode="human" if render else None)
        
        rewards = []
        lengths = []
        
        print(f"🔍 Evaluating agent for {num_episodes} episodes...")
        
        for episode in range(num_episodes):
            reward, length, _ = self.evaluate_episode(env, max_steps, render)
            rewards.append(reward)
            lengths.append(length)
            
            print(f"Episode {episode + 1:2d}: Reward = {reward:8.2f}, Length = {length:3d}")
        
        mean_reward = np.mean(rewards)
        mean_length = np.mean(lengths)
        std_reward = np.std(rewards)
        
        print("=" * 50)
        print(f"📊 Evaluation Results:")
        print(f"   Mean Reward: {mean_reward:8.2f} ± {std_reward:6.2f}")
        print(f"   Mean Length: {mean_length:8.2f}")
        print(f"   Best Reward: {max(rewards):8.2f}")
        print(f"   Worst Reward: {min(rewards):8.2f}")
        
        env.close()
        
        return mean_reward, mean_length, rewards, lengths
    
    def generate_video(self, output_path: str, max_steps: int = 1000, 
                      fps: int = 30, quality: int = 8) -> Tuple[float, int]:
        """
        Generate a video of the agent's performance.
        
        Args:
            output_path: Path to save the video
            max_steps: Maximum steps per episode
            fps: Frames per second for the video
            quality: Video quality (1-10, higher is better)
            
        Returns:
            Tuple of (total_reward, episode_length)
        """
        # Create environment with rendering
        env = gym.make(self.env_name, render_mode="rgb_array")
        
        print(f"🎬 Generating video: {output_path}")
        
        # Evaluate one episode and record frames
        reward, length, frames = self.evaluate_episode(env, max_steps, record=True)
        
        if frames:
            # Save video
            imageio.mimsave(output_path, frames, fps=fps, quality=quality)
            print(f"✅ Video saved: {output_path}")
            print(f"📊 Episode Reward: {reward:.2f}, Length: {length}")
        else:
            print("❌ No frames recorded. Check environment rendering.")
        
        env.close()
        
        return reward, length
    
    def plot_evaluation_results(self, rewards: List[float], lengths: List[int], 
                              save_path: Optional[str] = None) -> None:
        """
        Plot evaluation results.
        
        Args:
            rewards: List of episode rewards
            lengths: List of episode lengths
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(1, 2, figsize=(12, 5))
        
        # Rewards plot
        axes[0].plot(rewards, 'b-', alpha=0.7)
        axes[0].axhline(y=np.mean(rewards), color='r', linestyle='--', 
                      label=f'Mean: {np.mean(rewards):.2f}')
        axes[0].set_title('Episode Rewards')
        axes[0].set_xlabel('Episode')
        axes[0].set_ylabel('Reward')
        axes[0].legend()
        axes[0].grid(True)
        
        # Lengths plot
        axes[1].plot(lengths, 'g-', alpha=0.7)
        axes[1].axhline(y=np.mean(lengths), color='r', linestyle='--', 
                       label=f'Mean: {np.mean(lengths):.2f}')
        axes[1].set_title('Episode Lengths')
        axes[1].set_xlabel('Episode')
        axes[1].set_ylabel('Length')
        axes[1].legend()
        axes[1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Evaluation plot saved: {save_path}")
        
        plt.show()
    
    def benchmark_against_random(self, num_episodes: int = 10, 
                              max_steps: int = 1000) -> None:
        """
        Benchmark the trained agent against a random agent.
        
        Args:
            num_episodes: Number of episodes for comparison
            max_steps: Maximum steps per episode
        """
        print("🏁 Benchmarking trained agent vs random agent...")
        
        # Evaluate trained agent
        trained_reward, trained_length, _, _ = self.evaluate(
            num_episodes=num_episodes, max_steps=max_steps
        )
        
        # Evaluate random agent
        env = gym.make(self.env_name)
        random_rewards = []
        random_lengths = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0.0
            episode_length = 0
            
            for step in range(max_steps):
                action = env.action_space.sample()  # Random action
                next_state, reward, terminated, truncated, _ = env.step(action)
                done = terminated or truncated
                
                state = next_state
                total_reward += reward
                episode_length += 1
                
                if done:
                    break
            
            random_rewards.append(total_reward)
            random_lengths.append(episode_length)
        
        random_reward = np.mean(random_rewards)
        random_length = np.mean(random_lengths)
        
        env.close()
        
        # Print comparison
        print("\n📊 Benchmark Results:")
        print("=" * 50)
        print(f"Trained Agent:")
        print(f"   Mean Reward: {trained_reward:8.2f}")
        print(f"   Mean Length: {trained_length:8.2f}")
        print(f"Random Agent:")
        print(f"   Mean Reward: {random_reward:8.2f}")
        print(f"   Mean Length: {random_length:8.2f}")
        print(f"Improvement:")
        print(f"   Reward: {trained_reward - random_reward:8.2f} "
              f"({((trained_reward - random_reward) / abs(random_reward) * 100):.1f}%)")
        print(f"   Length: {trained_length - random_length:8.2f} "
              f"({((trained_length - random_length) / random_length * 100):.1f}%)")

