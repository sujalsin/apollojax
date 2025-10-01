#!/usr/bin/env python3
"""
Mock evaluation script to demonstrate how the trained model is used.
This simulates what happens during real evaluation.
"""

import json
import os
import sys
from datetime import datetime

import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def load_mock_model(model_path):
    """Load a mock trained model."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model not found: {model_path}")
    
    print(f"Loading model from: {model_path}")
    
    # Load the model data
    model_data = np.load(model_path, allow_pickle=True).item()
    
    print(f"Model loaded successfully!")
    print(f"   Episode: {model_data['episode']}")
    print(f"   Best reward: {model_data['training_metrics']['best_reward']:.2f}")
    print(f"   Average reward: {model_data['training_metrics']['average_reward']:.2f}")
    print(f"   Epsilon: {model_data['training_metrics']['epsilon']:.3f}")
    
    return model_data

def simulate_evaluation(model_data, num_episodes=5):
    """Simulate evaluating the trained model."""
    print(f"\nEvaluating model for {num_episodes} episodes...")
    
    # Simulate evaluation episodes
    rewards = []
    lengths = []
    
    for episode in range(1, num_episodes + 1):
        # Simulate episode with trained model (better performance than random)
        base_reward = model_data['training_metrics']['average_reward']
        reward = base_reward + np.random.randint(-10, 20)  # Some variation
        length = reward + np.random.randint(0, 10)  # Length correlates with reward
        
        rewards.append(reward)
        lengths.append(length)
        
        print(f"Episode {episode}: Reward = {reward:6.2f}, Length = {int(length):3d}")
    
    return rewards, lengths

def create_evaluation_report(rewards, lengths, model_data):
    """Create an evaluation report."""
    mean_reward = np.mean(rewards)
    std_reward = np.std(rewards)
    mean_length = np.mean(lengths)
    best_reward = max(rewards)
    worst_reward = min(rewards)
    
    report = {
        'evaluation_timestamp': datetime.now().isoformat(),
        'model_episode': model_data['episode'],
        'evaluation_episodes': len(rewards),
        'mean_reward': mean_reward,
        'std_reward': std_reward,
        'best_reward': best_reward,
        'worst_reward': worst_reward,
        'mean_length': mean_length,
        'rewards': rewards,
        'lengths': lengths
    }
    
    # Save report
    report_path = "logs/evaluation_report.json"
    with open(report_path, 'w') as f:
        json.dump(report, f, indent=2)
    
    return report, report_path

def main():
    """Main evaluation function."""
    import argparse
    
    parser = argparse.ArgumentParser(description="Mock DQN Evaluation")
    parser.add_argument("--model_path", type=str, default="checkpoints/final_model.pkl",
                       help="Path to trained model")
    parser.add_argument("--episodes", type=int, default=5,
                       help="Number of evaluation episodes")
    
    args = parser.parse_args()
    
    print("Mock DQN Model Evaluation")
    print("=" * 50)
    print(f"Model: {args.model_path}")
    print(f"Episodes: {args.episodes}")
    print("=" * 50)
    
    try:
        # Load the trained model
        model_data = load_mock_model(args.model_path)
        
        # Run evaluation
        rewards, lengths = simulate_evaluation(model_data, args.episodes)
        
        # Create evaluation report
        report, report_path = create_evaluation_report(rewards, lengths, model_data)
        
        # Print results
        print("\nEvaluation Results:")
        print("=" * 50)
        print(f"Mean Reward: {report['mean_reward']:.2f} ± {report['std_reward']:.2f}")
        print(f"Mean Length: {report['mean_length']:.2f}")
        print(f"Best Reward: {report['best_reward']:.2f}")
        print(f"Worst Reward: {report['worst_reward']:.2f}")
        print(f"Success Rate: {sum(1 for r in rewards if r > 0) / len(rewards) * 100:.1f}%")
        
        print(f"\nEvaluation report saved: {report_path}")
        
        # Show updated folder contents
        print("\nUpdated folder contents:")
        print("checkpoints/ folder:")
        if os.path.exists("checkpoints"):
            for file in sorted(os.listdir("checkpoints")):
                print(f"   {file}")
        
        print("\nlogs/ folder:")
        if os.path.exists("logs"):
            for file in sorted(os.listdir("logs")):
                print(f"   {file}")
        
        print("\nKey Points:")
        print("   • Model loaded from checkpoints/ folder")
        print("   • Evaluation results saved to logs/ folder")
        print("   • This demonstrates the complete workflow")
        print("   • Both folders are essential for the project!")
        
    except Exception as e:
        print(f"Evaluation failed: {e}")
        return False
    
    return True

if __name__ == "__main__":
    main()
