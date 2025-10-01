#!/usr/bin/env python3
"""
Phase 3: Training, Logging & Tuning
===================================

Main training script for the DQN agent. This script handles the complete
training pipeline with logging, evaluation, and checkpointing.
"""

import argparse
import os
import sys

import jax
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from dqn.agent import DQNAgent
from dqn.replay_buffer import ReplayBuffer
from training.trainer import DQNTrainer


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Train DQN Agent for LunarLander")
    
    # Environment arguments
    parser.add_argument("--env", type=str, default="LunarLander-v2",
                       help="Environment name")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # Training arguments
    parser.add_argument("--episodes", type=int, default=1000,
                       help="Number of training episodes")
    parser.add_argument("--max_steps", type=int, default=1000,
                       help="Maximum steps per episode")
    parser.add_argument("--batch_size", type=int, default=32,
                       help="Batch size for training")
    parser.add_argument("--buffer_size", type=int, default=100000,
                       help="Replay buffer size")
    
    # Agent arguments
    parser.add_argument("--learning_rate", type=float, default=1e-3,
                       help="Learning rate")
    parser.add_argument("--gamma", type=float, default=0.99,
                       help="Discount factor")
    parser.add_argument("--epsilon_start", type=float, default=1.0,
                       help="Initial exploration rate")
    parser.add_argument("--epsilon_end", type=float, default=0.01,
                       help="Final exploration rate")
    parser.add_argument("--epsilon_decay", type=int, default=1000,
                       help="Epsilon decay steps")
    parser.add_argument("--target_update_freq", type=int, default=100,
                       help="Target network update frequency")
    
    # Network arguments
    parser.add_argument("--hidden_dims", type=int, nargs='+', default=[256, 256],
                       help="Hidden layer dimensions")
    
    # Training control
    parser.add_argument("--eval_freq", type=int, default=100,
                       help="Evaluation frequency")
    parser.add_argument("--save_freq", type=int, default=200,
                       help="Checkpoint save frequency")
    parser.add_argument("--target_reward", type=float, default=200.0,
                       help="Target reward for success")
    
    # Logging arguments
    parser.add_argument("--log_dir", type=str, default="logs",
                       help="Logging directory")
    parser.add_argument("--save_dir", type=str, default="checkpoints",
                       help="Checkpoint directory")
    parser.add_argument("--plot", action="store_true",
                       help="Plot training curves")
    
    return parser.parse_args()


def main():
    """Main training function."""
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    jax.random.PRNGKey(args.seed)
    
    print("JAX-Accelerated DQN Training")
    print("=" * 50)
    print(f"Environment: {args.env}")
    print(f"Episodes: {args.episodes}")
    print(f"Learning Rate: {args.learning_rate}")
    print(f"Batch Size: {args.batch_size}")
    print(f"Buffer Size: {args.buffer_size}")
    print("=" * 50)
    
    # Create environment to get dimensions
    import gymnasium as gym
    try:
        env = gym.make(args.env)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        env.close()
    except Exception as e:
        print(f"Failed to create environment {args.env}: {e}")
        print("Falling back to CartPole-v1...")
        env = gym.make("CartPole-v1")
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        env.close()
        args.env = "CartPole-v1"
    
    print(f"State dimension: {state_dim}")
    print(f"Action dimension: {action_dim}")
    print(f"Hidden dimensions: {args.hidden_dims}")
    
    # Create agent
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        learning_rate=args.learning_rate,
        gamma=args.gamma,
        epsilon_start=args.epsilon_start,
        epsilon_end=args.epsilon_end,
        epsilon_decay=args.epsilon_decay,
        target_update_freq=args.target_update_freq,
        hidden_dims=tuple(args.hidden_dims),
        seed=args.seed
    )
    
    # Create replay buffer
    replay_buffer = ReplayBuffer(
        capacity=args.buffer_size,
        state_dim=state_dim,
        action_dim=action_dim,
        seed=args.seed
    )
    
    # Create trainer
    trainer = DQNTrainer(
        env_name=args.env,
        agent=agent,
        replay_buffer=replay_buffer,
        log_dir=args.log_dir,
        save_dir=args.save_dir
    )
    
    # Start training
    print("\nStarting training...")
    metrics = trainer.train(
        num_episodes=args.episodes,
        eval_freq=args.eval_freq,
        save_freq=args.save_freq,
        max_steps=args.max_steps,
        target_reward=args.target_reward
    )
    
    # Plot training curves if requested
    if args.plot:
        plot_path = os.path.join(args.log_dir, "training_curves.png")
        trainer.plot_training_curves(save_path=plot_path)
    
    # Print final statistics
    print("\nTraining Summary:")
    print(f"   Final Episode Reward: {metrics['episode_rewards'][-1]:.2f}")
    print(f"   Best Episode Reward: {max(metrics['episode_rewards']):.2f}")
    print(f"   Average Last 10 Episodes: {np.mean(metrics['episode_rewards'][-10:]):.2f}")
    print(f"   Average Last 100 Episodes: {np.mean(metrics['episode_rewards'][-100:]):.2f}")
    
    if metrics['eval_rewards']:
        print(f"   Final Evaluation Reward: {metrics['eval_rewards'][-1]:.2f}")
        print(f"   Best Evaluation Reward: {max(metrics['eval_rewards']):.2f}")
    
    print(f"\nCheckpoints saved in: {args.save_dir}")
    print(f"Logs saved in: {args.log_dir}")
    
    # Check if target was reached
    if metrics['eval_rewards'] and max(metrics['eval_rewards']) >= args.target_reward:
        print(f"\nSUCCESS! Target reward {args.target_reward} achieved!")
        print("Your DQN agent is ready for evaluation!")
    else:
        print(f"\nTarget reward {args.target_reward} not reached.")
        print("Try training for more episodes or adjusting hyperparameters.")


if __name__ == "__main__":
    main()

