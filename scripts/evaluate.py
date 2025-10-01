#!/usr/bin/env python3
"""
Phase 4: Evaluation & Packaging
===============================

Evaluation script for the trained DQN agent. This script loads a trained
model and evaluates its performance, optionally generating videos.
"""

import argparse
import os
import sys

import jax
import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

from dqn.agent import DQNAgent
from evaluation.evaluator import DQNEvaluator


def parse_args():
    """Parse command line arguments."""
    parser = argparse.ArgumentParser(description="Evaluate Trained DQN Agent")
    
    # Model arguments
    parser.add_argument("--model_path", type=str, required=True,
                       help="Path to trained model checkpoint")
    parser.add_argument("--env", type=str, default="LunarLander-v2",
                       help="Environment name")
    parser.add_argument("--seed", type=int, default=42,
                       help="Random seed")
    
    # Evaluation arguments
    parser.add_argument("--episodes", type=int, default=10,
                       help="Number of episodes to evaluate")
    parser.add_argument("--max_steps", type=int, default=1000,
                       help="Maximum steps per episode")
    parser.add_argument("--render", action="store_true",
                       help="Render the environment")
    
    # Video generation
    parser.add_argument("--video_path", type=str, default=None,
                       help="Path to save video (if None, no video generated)")
    parser.add_argument("--fps", type=int, default=30,
                       help="Frames per second for video")
    parser.add_argument("--quality", type=int, default=8,
                       help="Video quality (1-10)")
    
    # Output arguments
    parser.add_argument("--output_dir", type=str, default="evaluation_results",
                       help="Directory for evaluation outputs")
    parser.add_argument("--plot", action="store_true",
                       help="Plot evaluation results")
    
    return parser.parse_args()


def load_agent(model_path: str, env_name: str, seed: int = 42) -> DQNAgent:
    """
    Load a trained agent from checkpoint.
    
    Args:
        model_path: Path to model checkpoint
        env_name: Environment name
        seed: Random seed
        
    Returns:
        Loaded DQN agent
    """
    # Create environment to get dimensions
    import gymnasium as gym
    try:
        env = gym.make(env_name)
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        env.close()
    except Exception as e:
        print(f"❌ Failed to create environment {env_name}: {e}")
        print("🔄 Falling back to CartPole-v1...")
        env = gym.make("CartPole-v1")
        state_dim = env.observation_space.shape[0]
        action_dim = env.action_space.n
        env.close()
        env_name = "CartPole-v1"
    
    # Create agent
    agent = DQNAgent(
        state_dim=state_dim,
        action_dim=action_dim,
        seed=seed
    )
    
    # Load checkpoint
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model checkpoint not found: {model_path}")
    
    print(f"📂 Loading model from: {model_path}")
    agent.load_checkpoint(model_path)
    
    return agent


def main():
    """Main evaluation function."""
    args = parse_args()
    
    # Set random seeds
    np.random.seed(args.seed)
    jax.random.PRNGKey(args.seed)
    
    print("DQN Agent Evaluation")
    print("=" * 50)
    print(f"Model: {args.model_path}")
    print(f"Environment: {args.env}")
    print(f"Episodes: {args.episodes}")
    print("=" * 50)
    
    # Create output directory
    os.makedirs(args.output_dir, exist_ok=True)
    
    try:
        # Load trained agent
        agent = load_agent(args.model_path, args.env, args.seed)
        
        # Create evaluator
        evaluator = DQNEvaluator(args.env, agent)
        
        # Run evaluation
        mean_reward, mean_length, rewards, lengths = evaluator.evaluate(
            num_episodes=args.episodes,
            max_steps=args.max_steps,
            render=args.render
        )
        
        # Generate video if requested
        if args.video_path:
            print(f"\nGenerating video...")
            video_reward, video_length = evaluator.generate_video(
                output_path=args.video_path,
                max_steps=args.max_steps,
                fps=args.fps,
                quality=args.quality
            )
            print(f"Video saved: {args.video_path}")
        
        # Plot results if requested
        if args.plot:
            plot_path = os.path.join(args.output_dir, "evaluation_results.png")
            evaluator.plot_evaluation_results(rewards, lengths, save_path=plot_path)
        
        # Benchmark against random agent
        print(f"\nBenchmarking against random agent...")
        evaluator.benchmark_against_random(num_episodes=args.episodes, max_steps=args.max_steps)
        
        # Save results
        results_path = os.path.join(args.output_dir, "evaluation_results.txt")
        with open(results_path, 'w') as f:
            f.write("DQN Agent Evaluation Results\n")
            f.write("=" * 50 + "\n")
            f.write(f"Model: {args.model_path}\n")
            f.write(f"Environment: {args.env}\n")
            f.write(f"Episodes: {args.episodes}\n")
            f.write(f"Mean Reward: {mean_reward:.2f}\n")
            f.write(f"Mean Length: {mean_length:.2f}\n")
            f.write(f"Best Reward: {max(rewards):.2f}\n")
            f.write(f"Worst Reward: {min(rewards):.2f}\n")
            f.write(f"Std Reward: {np.std(rewards):.2f}\n")
        
        print(f"\nResults saved: {results_path}")
        
        # Final summary
        print(f"\nFinal Summary:")
        print(f"   Mean Reward: {mean_reward:.2f}")
        print(f"   Mean Length: {mean_length:.2f}")
        print(f"   Success Rate: {sum(1 for r in rewards if r > 0) / len(rewards) * 100:.1f}%")
        
        if mean_reward >= 200:
            print("SUCCESS! Agent achieved target performance!")
        else:
            print("Agent did not reach target performance.")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()

