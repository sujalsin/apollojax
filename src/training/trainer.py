"""
Training utilities for the DQN agent.
This module provides the main training loop and logging functionality.
"""

import os
from typing import Dict, List, Optional, Tuple

import gymnasium as gym
import jax
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

from ..dqn.agent import DQNAgent
from ..dqn.replay_buffer import ReplayBuffer


class DQNTrainer:
    """
    Trainer class for the DQN agent.
    
    This class handles the training loop, logging, and evaluation
    of the DQN agent.
    """
    
    def __init__(self, env_name: str, agent: DQNAgent, replay_buffer: ReplayBuffer,
                 log_dir: str = "logs", save_dir: str = "checkpoints"):
        """
        Initialize the trainer.
        
        Args:
            env_name: Name of the environment
            agent: DQN agent to train
            replay_buffer: Experience replay buffer
            log_dir: Directory for logging
            save_dir: Directory for saving checkpoints
        """
        self.env_name = env_name
        self.agent = agent
        self.replay_buffer = replay_buffer
        self.log_dir = log_dir
        self.save_dir = save_dir
        
        # Create directories
        os.makedirs(log_dir, exist_ok=True)
        os.makedirs(save_dir, exist_ok=True)
        
        # Training metrics
        self.episode_rewards = []
        self.episode_lengths = []
        self.training_losses = []
        self.epsilon_history = []
        
        # Evaluation metrics
        self.eval_rewards = []
        self.eval_lengths = []
    
    def train_episode(self, env: gym.Env, max_steps: int = 1000) -> Tuple[float, int, float]:
        """
        Train the agent for one episode.
        
        Args:
            env: Environment to train in
            max_steps: Maximum steps per episode
            
        Returns:
            Tuple of (total_reward, episode_length, average_loss)
        """
        state, _ = env.reset()
        total_reward = 0.0
        episode_length = 0
        losses = []
        
        for step in range(max_steps):
            # Get action from agent
            action = self.agent.get_action(state, training=True)
            
            # Take action in environment
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            # Store experience in replay buffer
            self.replay_buffer.add(state, action, reward, next_state, done)
            
            # Train agent if buffer has enough experiences
            if len(self.replay_buffer) >= 32:  # Minimum batch size
                loss = self.agent.train_step(self.replay_buffer)
                losses.append(loss)
            
            # Update state and metrics
            state = next_state
            total_reward += reward
            episode_length += 1
            
            # Check if episode is done
            if done:
                break
        
        # Calculate average loss
        avg_loss = np.mean(losses) if losses else 0.0
        
        return total_reward, episode_length, avg_loss
    
    def evaluate(self, env: gym.Env, num_episodes: int = 10, 
                 max_steps: int = 1000, render: bool = False) -> Tuple[float, float]:
        """
        Evaluate the agent.
        
        Args:
            env: Environment to evaluate in
            num_episodes: Number of episodes to evaluate
            max_steps: Maximum steps per episode
            render: Whether to render the environment
            
        Returns:
            Tuple of (mean_reward, mean_length)
        """
        rewards = []
        lengths = []
        
        for episode in range(num_episodes):
            state, _ = env.reset()
            total_reward = 0.0
            episode_length = 0
            
            for step in range(max_steps):
                if render:
                    env.render()
                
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
            
            rewards.append(total_reward)
            lengths.append(episode_length)
        
        mean_reward = np.mean(rewards)
        mean_length = np.mean(lengths)
        
        return mean_reward, mean_length
    
    def train(self, num_episodes: int = 1000, eval_freq: int = 100, 
              save_freq: int = 200, max_steps: int = 1000,
              target_reward: float = 200.0) -> Dict[str, List[float]]:
        """
        Train the DQN agent.
        
        Args:
            num_episodes: Number of episodes to train
            eval_freq: Frequency of evaluation
            save_freq: Frequency of saving checkpoints
            max_steps: Maximum steps per episode
            target_reward: Target reward for success
            
        Returns:
            Dictionary with training metrics
        """
        # Create environment
        env = gym.make(self.env_name)
        
        print(f"🚀 Starting DQN training for {num_episodes} episodes...")
        print(f"🎯 Target reward: {target_reward}")
        print("=" * 60)
        
        # Training loop
        for episode in tqdm(range(num_episodes), desc="Training"):
            # Train one episode
            reward, length, loss = self.train_episode(env, max_steps)
            
            # Store metrics
            self.episode_rewards.append(reward)
            self.episode_lengths.append(length)
            self.training_losses.append(loss)
            
            # Get current epsilon
            info = self.agent.get_info()
            self.epsilon_history.append(info['epsilon'])
            
            # Log progress
            if episode % 10 == 0:
                avg_reward = np.mean(self.episode_rewards[-10:])
                avg_loss = np.mean(self.training_losses[-10:])
                print(f"Episode {episode:4d}: Reward = {reward:8.2f}, "
                      f"Avg Reward = {avg_reward:8.2f}, Loss = {loss:8.4f}, "
                      f"Epsilon = {info['epsilon']:.3f}")
            
            # Evaluation
            if episode % eval_freq == 0 and episode > 0:
                eval_reward, eval_length = self.evaluate(env, num_episodes=5)
                self.eval_rewards.append(eval_reward)
                self.eval_lengths.append(eval_length)
                
                print(f"📊 Evaluation at episode {episode}: "
                      f"Mean Reward = {eval_reward:8.2f}, Mean Length = {eval_length:8.2f}")
                
                # Check if target reached
                if eval_reward >= target_reward:
                    print(f"🎉 Target reward {target_reward} reached at episode {episode}!")
                    break
            
            # Save checkpoint
            if episode % save_freq == 0 and episode > 0:
                checkpoint_path = os.path.join(self.save_dir, f"checkpoint_episode_{episode}.pkl")
                self.agent.save_checkpoint(checkpoint_path)
                print(f"💾 Checkpoint saved: {checkpoint_path}")
        
        # Final evaluation
        print("\n🏁 Training completed! Running final evaluation...")
        final_reward, final_length = self.evaluate(env, num_episodes=10)
        print(f"📈 Final Performance: Mean Reward = {final_reward:8.2f}, "
              f"Mean Length = {final_length:8.2f}")
        
        # Save final model
        final_checkpoint = os.path.join(self.save_dir, "final_model.pkl")
        self.agent.save_checkpoint(final_checkpoint)
        print(f"💾 Final model saved: {final_checkpoint}")
        
        env.close()
        
        return {
            'episode_rewards': self.episode_rewards,
            'episode_lengths': self.episode_lengths,
            'training_losses': self.training_losses,
            'epsilon_history': self.epsilon_history,
            'eval_rewards': self.eval_rewards,
            'eval_lengths': self.eval_lengths
        }
    
    def plot_training_curves(self, save_path: Optional[str] = None) -> None:
        """
        Plot training curves.
        
        Args:
            save_path: Path to save the plot
        """
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        
        # Episode rewards
        axes[0, 0].plot(self.episode_rewards)
        axes[0, 0].set_title('Episode Rewards')
        axes[0, 0].set_xlabel('Episode')
        axes[0, 0].set_ylabel('Reward')
        axes[0, 0].grid(True)
        
        # Training losses
        axes[0, 1].plot(self.training_losses)
        axes[0, 1].set_title('Training Loss')
        axes[0, 1].set_xlabel('Episode')
        axes[0, 1].set_ylabel('Loss')
        axes[0, 1].grid(True)
        
        # Epsilon decay
        axes[1, 0].plot(self.epsilon_history)
        axes[1, 0].set_title('Epsilon Decay')
        axes[1, 0].set_xlabel('Episode')
        axes[1, 0].set_ylabel('Epsilon')
        axes[1, 0].grid(True)
        
        # Evaluation rewards
        if self.eval_rewards:
            axes[1, 1].plot(self.eval_rewards)
            axes[1, 1].set_title('Evaluation Rewards')
            axes[1, 1].set_xlabel('Evaluation')
            axes[1, 1].set_ylabel('Reward')
            axes[1, 1].grid(True)
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
            print(f"📊 Training curves saved: {save_path}")
        
        plt.show()

