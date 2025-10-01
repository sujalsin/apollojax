#!/usr/bin/env python3
"""
Mock training script to demonstrate folder functionality without requiring JAX.
This simulates what happens during real training.
"""

import json
import os
import sys
import time
from datetime import datetime

import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def create_mock_checkpoint(episode, is_final=False):
    """Create a mock checkpoint file."""
    checkpoint_data = {
        'episode': episode,
        'timestamp': datetime.now().isoformat(),
        'model_weights': {
            'layer_1': np.random.randn(4, 256).tolist(),
            'layer_2': np.random.randn(256, 256).tolist(),
            'output': np.random.randn(256, 2).tolist()
        },
        'optimizer_state': {
            'step': episode * 100,
            'learning_rate': 0.001
        },
        'training_metrics': {
            'best_reward': min(200, episode * 2),
            'average_reward': min(180, episode * 1.8),
            'epsilon': max(0.01, 1.0 - episode * 0.01)
        }
    }
    
    if is_final:
        filename = "checkpoints/final_model.pkl"
    else:
        filename = f"checkpoints/checkpoint_episode_{episode}.pkl"
    
    # Save as numpy file (simulating the real format)
    np.save(filename, checkpoint_data)
    return filename

def create_training_logs(episode, rewards, losses, epsilon_values):
    """Create training log files."""
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # Create training metrics
    metrics = {
        'episode': episode,
        'rewards': rewards,
        'losses': losses,
        'epsilon_values': epsilon_values,
        'timestamp': datetime.now().isoformat()
    }
    
    metrics_path = os.path.join(log_dir, "training_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(metrics, f, indent=2)
    
    # Create TensorBoard-style log
    tb_log_path = os.path.join(log_dir, f"events.out.tfevents.{episode}")
    with open(tb_log_path, 'w') as f:
        f.write(f"# TensorBoard event file for episode {episode}\n")
        f.write(f"# Episode reward: {rewards[-1] if rewards else 0}\n")
        f.write(f"# Training loss: {losses[-1] if losses else 0}\n")
        f.write(f"# Epsilon: {epsilon_values[-1] if epsilon_values else 0}\n")
    
    return metrics_path, tb_log_path

def simulate_training(episodes=10, save_freq=5, eval_freq=5):
    """Simulate the training process."""
    print("Starting Mock DQN Training")
    print("=" * 50)
    print(f"Episodes: {episodes}")
    print(f"Save frequency: {save_freq}")
    print(f"Evaluation frequency: {eval_freq}")
    print("=" * 50)
    
    # Initialize tracking variables
    all_rewards = []
    all_losses = []
    all_epsilon = []
    
    for episode in range(1, episodes + 1):
        # Simulate episode
        reward = np.random.randint(10, 50) + episode * 2  # Improving over time
        loss = max(0.01, 0.5 - episode * 0.05)  # Decreasing over time
        epsilon = max(0.01, 1.0 - episode * 0.1)  # Decreasing over time
        
        all_rewards.append(reward)
        all_losses.append(loss)
        all_epsilon.append(epsilon)
        
        print(f"Episode {episode:2d}: Reward = {reward:6.2f}, Loss = {loss:.4f}, Epsilon = {epsilon:.3f}")
        
        # Create logs every episode
        create_training_logs(episode, all_rewards, all_losses, all_epsilon)
        
        # Save checkpoint at specified intervals
        if episode % save_freq == 0:
            checkpoint_path = create_mock_checkpoint(episode)
            print(f"Checkpoint saved: {checkpoint_path}")
        
        # Simulate evaluation
        if episode % eval_freq == 0:
            eval_reward = np.mean(all_rewards[-5:])  # Average of last 5 episodes
            print(f"Evaluation: Mean Reward = {eval_reward:.2f}")
        
        # Small delay to simulate training time
        time.sleep(0.1)
    
    # Save final model
    final_checkpoint = create_mock_checkpoint(episodes, is_final=True)
    print(f"Final model saved: {final_checkpoint}")
    
    return all_rewards, all_losses, all_epsilon

def show_folder_contents():
    """Show what's in the folders after training."""
    print("\nFolder Contents After Training:")
    print("=" * 50)
    
    # Show checkpoints
    print("\ncheckpoints/ folder:")
    if os.path.exists("checkpoints"):
        files = os.listdir("checkpoints")
        if files:
            for file in sorted(files):
                file_path = os.path.join("checkpoints", file)
                size = os.path.getsize(file_path)
                print(f"   {file} ({size:,} bytes)")
        else:
            print("   (empty)")
    
    # Show logs
    print("\nlogs/ folder:")
    if os.path.exists("logs"):
        files = os.listdir("logs")
        if files:
            for file in sorted(files):
                file_path = os.path.join("logs", file)
                size = os.path.getsize(file_path)
                print(f"   {file} ({size:,} bytes)")
        else:
            print("   (empty)")

def main():
    """Main function to run mock training."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Mock DQN Training Demo")
    parser.add_argument("--episodes", type=int, default=10, help="Number of episodes")
    parser.add_argument("--save_freq", type=int, default=5, help="Checkpoint save frequency")
    parser.add_argument("--eval_freq", type=int, default=5, help="Evaluation frequency")
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs("checkpoints", exist_ok=True)
    os.makedirs("logs", exist_ok=True)
    
    print("Mock Training Demo")
    print("This simulates what happens during real DQN training")
    print("and shows how the folders get populated.")
    print()
    
    # Show initial state
    print("Initial state:")
    show_folder_contents()
    
    # Run mock training
    print("\nRunning mock training...")
    rewards, losses, epsilon = simulate_training(args.episodes, args.save_freq, args.eval_freq)
    
    # Show final state
    print("\nFinal state:")
    show_folder_contents()
    
    # Show summary
    print("\nTraining Summary:")
    print(f"   Episodes completed: {len(rewards)}")
    print(f"   Final reward: {rewards[-1]:.2f}")
    print(f"   Best reward: {max(rewards):.2f}")
    print(f"   Average reward: {np.mean(rewards):.2f}")
    print(f"   Final loss: {losses[-1]:.4f}")
    print(f"   Final epsilon: {epsilon[-1]:.3f}")
    
    print("\nKey Points:")
    print("   • checkpoints/ now contains trained models")
    print("   • logs/ now contains training data and metrics")
    print("   • This is exactly what happens during real training")
    print("   • The folders are essential for model persistence")

if __name__ == "__main__":
    main()
