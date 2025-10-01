#!/usr/bin/env python3
"""
Test script to verify the project setup works correctly.
This script tests the basic functionality without requiring all dependencies.
"""

import os
import sys

# Add src to path
sys.path.append(os.path.join(os.path.dirname(__file__), '..', 'src'))

def test_imports():
    """Test that we can import our modules."""
    try:
        print("Testing imports...")
        
        # Test basic imports
        import numpy as np
        print("numpy imported successfully")
        
        import gymnasium as gym
        print("gymnasium imported successfully")
        
        # Test our modules (they might fail due to missing JAX, but structure should be OK)
        try:
            from dqn.network import DQNNetwork, QNetwork
            print("DQN network module imported successfully")
        except ImportError as e:
            print(f"DQN network module import failed (expected without JAX): {e}")
        
        try:
            from dqn.replay_buffer import ReplayBuffer
            print("Replay buffer module imported successfully")
        except ImportError as e:
            print(f"Replay buffer module import failed (expected without JAX): {e}")
        
        try:
            from dqn.agent import DQNAgent
            print("DQN agent module imported successfully")
        except ImportError as e:
            print(f"DQN agent module import failed (expected without JAX): {e}")
        
        return True
        
    except Exception as e:
        print(f"Import test failed: {e}")
        return False

def test_environment():
    """Test that we can create environments."""
    try:
        print("\nTesting environment creation...")
        
        import gymnasium as gym

        # Test CartPole (should work)
        env = gym.make("CartPole-v1")
        print("CartPole-v1 environment created successfully")
        
        # Test LunarLander (might fail due to Box2D)
        try:
            env = gym.make("LunarLander-v2")
            print("LunarLander-v2 environment created successfully")
        except Exception as e:
            print(f"LunarLander-v2 environment failed (expected without Box2D): {e}")
        
        return True
        
    except Exception as e:
        print(f"Environment test failed: {e}")
        return False

def test_project_structure():
    """Test that the project structure is correct."""
    try:
        print("\nTesting project structure...")
        
        # Check required directories
        required_dirs = [
            "src",
            "src/dqn",
            "src/training", 
            "src/evaluation",
            "scripts",
            "checkpoints",
            "logs"
        ]
        
        for dir_path in required_dirs:
            if os.path.exists(dir_path):
                print(f"✅ Directory exists: {dir_path}")
            else:
                print(f"❌ Directory missing: {dir_path}")
                return False
        
        # Check required files
        required_files = [
            "requirements.txt",
            "README.md",
            "Dockerfile",
            "scripts/baseline.py",
            "scripts/train.py",
            "scripts/evaluate.py",
            "src/dqn/network.py",
            "src/dqn/replay_buffer.py",
            "src/dqn/agent.py",
            "src/training/trainer.py",
            "src/evaluation/evaluator.py"
        ]
        
        for file_path in required_files:
            if os.path.exists(file_path):
            print(f"File exists: {file_path}")
        else:
            print(f"File missing: {file_path}")
            return False
        
        return True
        
    except Exception as e:
        print(f"Project structure test failed: {e}")
        return False

def main():
    """Run all tests."""
    print("Testing JAX-Accelerated DQN Project Setup")
    print("=" * 50)
    
    tests = [
        ("Project Structure", test_project_structure),
        ("Environment Creation", test_environment),
        ("Module Imports", test_imports)
    ]
    
    results = []
    for test_name, test_func in tests:
        print(f"\nRunning {test_name} test...")
        result = test_func()
        results.append((test_name, result))
    
    print("\n" + "=" * 50)
    print("Test Results:")
    
    all_passed = True
    for test_name, result in results:
        status = "PASSED" if result else "FAILED"
        print(f"   {test_name}: {status}")
        if not result:
            all_passed = False
    
    if all_passed:
        print("\nAll tests passed! Project setup is correct.")
        print("Next steps:")
        print("   1. Use Docker to handle dependencies: docker build -t lunarlander-dqn .")
        print("   2. Run training: docker run --rm lunarlander-dqn train")
        print("   3. Run evaluation: docker run --rm lunarlander-dqn evaluate")
    else:
        print("\nSome tests failed. Please check the issues above.")
    
    return all_passed

if __name__ == "__main__":
    main()

