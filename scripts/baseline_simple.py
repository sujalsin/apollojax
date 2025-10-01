#!/usr/bin/env python3
"""
Phase 1: Environment Setup & Baseline (Simplified)
=================================================

This script establishes a baseline performance by running a random agent
in a simple environment. For now, we'll use CartPole-v1 as a substitute
until we can properly install Box2D for LunarLander.

Expected baseline score: ~20-30 (random performance)
Target DQN score: 200+ (successful performance)
"""

import argparse
from typing import Tuple

import gymnasium as gym
import numpy as np


def run_random_episode(env: gym.Env, render: bool = False) -> Tuple[float, int]:
    """
    Run a single episode with random actions.
    
    Args:
        env: The environment
        render: Whether to render the environment
        
    Returns:
        Tuple of (total_reward, episode_length)
    """
    state, _ = env.reset()
    total_reward = 0.0
    episode_length = 0
    
    while True:
        if render:
            env.render()
            
        # Random action selection
        action = env.action_space.sample()
        
        # Take action and observe result
        next_state, reward, terminated, truncated, _ = env.step(action)
        total_reward += reward
        episode_length += 1
        
        # Check if episode is done
        if terminated or truncated:
            break
            
        state = next_state
    
    return total_reward, episode_length


def main():
    """Run baseline evaluation with random agent."""
    parser = argparse.ArgumentParser(description="Environment Random Agent Baseline")
    parser.add_argument("--episodes", type=int, default=10, 
                       help="Number of episodes to run")
    parser.add_argument("--render", action="store_true", 
                       help="Render the environment")
    parser.add_argument("--seed", type=int, default=42, 
                       help="Random seed for reproducibility")
    parser.add_argument("--env", type=str, default="CartPole-v1",
                       help="Environment to use (CartPole-v1 or LunarLander-v2)")
    
    args = parser.parse_args()
    
    # Set random seeds for reproducibility
    np.random.seed(args.seed)
    
    # Create environment
    print(f"🚀 Initializing {args.env} environment...")
    try:
        env = gym.make(args.env, render_mode="human" if args.render else None)
    except Exception as e:
        print(f"❌ Failed to create {args.env}: {e}")
        print("🔄 Falling back to CartPole-v1...")
        env = gym.make("CartPole-v1", render_mode="human" if args.render else None)
    
    print(f"📊 Running baseline with {args.episodes} episodes...")
    print("=" * 50)
    
    # Run episodes
    rewards = []
    lengths = []
    
    for episode in range(args.episodes):
        reward, length = run_random_episode(env, args.render)
        rewards.append(reward)
        lengths.append(length)
        
        print(f"Episode {episode + 1:3d}: Reward = {reward:8.2f}, Length = {length:3d}")
    
    # Calculate statistics
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_length = np.mean(lengths)
    
    print("=" * 50)
    print(f"📈 Baseline Results:")
    print(f"   Mean Reward: {mean_reward:8.2f} ± {std_reward:6.2f}")
    print(f"   Mean Length: {mean_length:8.2f}")
    print(f"   Best Reward: {max(rewards):8.2f}")
    print(f"   Worst Reward: {min(rewards):8.2f}")
    print()
    print("🎯 Target for DQN: 200+ average reward")
    print("💡 This baseline shows the challenge our DQN agent must overcome!")
    
    env.close()


if __name__ == "__main__":
    main()

