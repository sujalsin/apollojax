#!/usr/bin/env python3
"""
Demo script to show what the checkpoints/ and logs/ folders will contain
when the training and evaluation scripts are run.
"""

import json
import os
import sys
from datetime import datetime

import numpy as np

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def create_example_checkpoint():
    """Create an example checkpoint file to show what gets saved."""
    print("Creating example checkpoint file...")
    
    # Create a mock checkpoint (this is what the training script would save)
    example_checkpoint = {
        'q_network_params': {
            'Dense_0': {'kernel': np.random.randn(4, 256), 'bias': np.random.randn(256)},
            'Dense_1': {'kernel': np.random.randn(256, 256), 'bias': np.random.randn(256)},
            'Dense_2': {'kernel': np.random.randn(256, 2), 'bias': np.random.randn(2)}
        },
        'target_network_params': {
            'Dense_0': {'kernel': np.random.randn(4, 256), 'bias': np.random.randn(256)},
            'Dense_1': {'kernel': np.random.randn(256, 256), 'bias': np.random.randn(256)},
            'Dense_2': {'kernel': np.random.randn(256, 2), 'bias': np.random.randn(2)}
        },
        'optimizer_state': {
            'step': 1000,
            'param_states': {}
        },
        'step_count': 1000,
        'episode_count': 50,
        'training_metrics': {
            'best_reward': 195.0,
            'average_reward': 180.0,
            'epsilon': 0.1
        }
    }
    
    # Save example checkpoint
    checkpoint_path = "checkpoints/example_model.pkl"
    np.save(checkpoint_path, example_checkpoint)
    print(f"Created example checkpoint: {checkpoint_path}")
    
    return checkpoint_path

def create_example_logs():
    """Create example log files to show what gets stored."""
    print("Creating example log files...")
    
    # Create TensorBoard-style log directory structure
    log_dir = "logs"
    os.makedirs(log_dir, exist_ok=True)
    
    # Create example training metrics
    training_metrics = {
        'episode_rewards': [10, 15, 25, 30, 45, 60, 80, 95, 120, 150, 180, 195],
        'episode_lengths': [20, 25, 30, 35, 40, 45, 50, 55, 60, 65, 70, 75],
        'training_losses': [0.5, 0.4, 0.3, 0.25, 0.2, 0.15, 0.1, 0.08, 0.05, 0.03, 0.02, 0.01],
        'epsilon_values': [1.0, 0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05, 0.01],
        'evaluation_rewards': [50, 80, 120, 150, 180, 195]
    }
    
    # Save training metrics as JSON
    metrics_path = os.path.join(log_dir, "training_metrics.json")
    with open(metrics_path, 'w') as f:
        json.dump(training_metrics, f, indent=2)
    print(f"Created training metrics: {metrics_path}")
    
    # Create example TensorBoard log file (simplified)
    tb_log_path = os.path.join(log_dir, "events.out.tfevents.example")
    with open(tb_log_path, 'w') as f:
        f.write("# TensorBoard event file\n")
        f.write("# This would contain binary data for TensorBoard visualization\n")
        f.write(f"# Created: {datetime.now().isoformat()}\n")
    print(f"Created TensorBoard log: {tb_log_path}")
    
    # Create training configuration log
    config_path = os.path.join(log_dir, "training_config.json")
    config = {
        'environment': 'CartPole-v1',
        'episodes': 1000,
        'learning_rate': 0.001,
        'gamma': 0.99,
        'epsilon_start': 1.0,
        'epsilon_end': 0.01,
        'batch_size': 32,
        'buffer_size': 10000,
        'target_update_freq': 100,
        'hidden_dims': [256, 256],
        'seed': 42
    }
    with open(config_path, 'w') as f:
        json.dump(config, f, indent=2)
    print(f"Created training config: {config_path}")
    
    return log_dir

def show_folder_contents():
    """Show what's now in the folders."""
    print("\nCurrent folder contents:")
    print("=" * 50)
    
    # Show checkpoints folder
    print("\ncheckpoints/ folder:")
    if os.path.exists("checkpoints"):
        files = os.listdir("checkpoints")
        if files:
            for file in files:
                file_path = os.path.join("checkpoints", file)
                size = os.path.getsize(file_path)
                print(f"   {file} ({size} bytes)")
        else:
            print("   (empty)")
    
    # Show logs folder
    print("\nlogs/ folder:")
    if os.path.exists("logs"):
        files = os.listdir("logs")
        if files:
            for file in files:
                file_path = os.path.join("logs", file)
                size = os.path.getsize(file_path)
                print(f"   {file} ({size} bytes)")
        else:
            print("   (empty)")

def demonstrate_usage():
    """Demonstrate how these folders get used."""
    print("\nHow these folders get used:")
    print("=" * 50)
    
    print("\n1. During Training:")
    print("   • checkpoints/ gets populated with model weights every 200 episodes")
    print("   • logs/ gets populated with training metrics and TensorBoard data")
    print("   • Example: python scripts/train.py --episodes 1000")
    
    print("\n2. During Evaluation:")
    print("   • checkpoints/ provides the trained model to load")
    print("   • logs/ provides training history for analysis")
    print("   • Example: python scripts/evaluate.py --model_path checkpoints/final_model.pkl")
    
    print("\n3. During Monitoring:")
    print("   • logs/ contains TensorBoard data for visualization")
    print("   • Example: tensorboard --logdir logs/")
    
    print("\n4. During Docker Usage:")
    print("   • Folders are mounted as volumes to persist data")
    print("   • Example: docker run -v $(pwd)/checkpoints:/app/checkpoints ...")

def main():
    """Main demonstration function."""
    print("Folder Contents Demonstration")
    print("=" * 50)
    print("This script shows what the checkpoints/ and logs/ folders")
    print("will contain when you run the training and evaluation scripts.")
    print("=" * 50)
    
    # Show current state
    print("\nCurrent state (before demo):")
    show_folder_contents()
    
    # Create example files
    print("\nCreating example files...")
    checkpoint_path = create_example_checkpoint()
    log_dir = create_example_logs()
    
    # Show new state
    print("\nNew state (after demo):")
    show_folder_contents()
    
    # Demonstrate usage
    demonstrate_usage()
    
    print("\nKey Points:")
    print("   • These folders start empty")
    print("   • They get populated when you run training/evaluation")
    print("   • They're essential for model persistence and monitoring")
    print("   • They're created automatically by the scripts")
    
    print("\nNext Steps:")
    print("   1. Run training: python scripts/train.py --episodes 100")
    print("   2. Check folders: ls checkpoints/ logs/")
    print("   3. Run evaluation: python scripts/evaluate.py --model_path checkpoints/final_model.pkl")
    print("   4. Monitor training: tensorboard --logdir logs/")

if __name__ == "__main__":
    main()
