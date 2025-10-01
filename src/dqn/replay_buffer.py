"""
Experience Replay Buffer implementation for DQN.
This module provides an efficient circular buffer for storing and sampling
past experiences (state, action, reward, next_state, done) for training.
"""

from collections import namedtuple
from typing import Optional, Tuple

import jax
import jax.numpy as jnp
import numpy as np

# Experience tuple for type safety
Experience = namedtuple('Experience', ['state', 'action', 'reward', 'next_state', 'done'])


class ReplayBuffer:
    """
    Experience Replay Buffer for DQN training.
    
    This buffer stores past experiences and provides methods for sampling
    random batches for training. It uses a circular buffer implementation
    for efficient memory usage.
    """
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int, seed: int = 42):
        """
        Initialize the replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            seed: Random seed for sampling
        """
        self.capacity = capacity
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.seed = seed
        
        # Initialize storage arrays
        self.states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.actions = np.zeros((capacity,), dtype=np.int32)
        self.rewards = np.zeros((capacity,), dtype=np.float32)
        self.next_states = np.zeros((capacity, state_dim), dtype=np.float32)
        self.dones = np.zeros((capacity,), dtype=np.bool_)
        
        # Buffer state
        self.size = 0
        self.position = 0
        self.rng = np.random.RandomState(seed)
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool) -> None:
        """
        Add a new experience to the buffer.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state after action
            done: Whether episode terminated
        """
        # Store experience at current position
        self.states[self.position] = state
        self.actions[self.position] = action
        self.rewards[self.position] = reward
        self.next_states[self.position] = next_state
        self.dones[self.position] = done
        
        # Update buffer state
        self.position = (self.position + 1) % self.capacity
        if self.size < self.capacity:
            self.size += 1
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                             np.ndarray, np.ndarray]:
        """
        Sample a random batch of experiences.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones)
        """
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} experiences from buffer of size {self.size}")
        
        # Sample random indices
        indices = self.rng.choice(self.size, size=batch_size, replace=False)
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices]
        )
    
    def sample_jax(self, batch_size: int, rng_key: jax.random.PRNGKey) -> Tuple[jnp.ndarray, jnp.ndarray, 
                                                                              jnp.ndarray, jnp.ndarray, jnp.ndarray]:
        """
        Sample a random batch of experiences using JAX random key.
        
        Args:
            batch_size: Number of experiences to sample
            rng_key: JAX random key
            
        Returns:
            Tuple of JAX arrays (states, actions, rewards, next_states, dones)
        """
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} experiences from buffer of size {self.size}")
        
        # Sample random indices using JAX
        indices = jax.random.choice(rng_key, self.size, shape=(batch_size,), replace=False)
        
        return (
            jnp.array(self.states[indices]),
            jnp.array(self.actions[indices]),
            jnp.array(self.rewards[indices]),
            jnp.array(self.next_states[indices]),
            jnp.array(self.dones[indices])
        )
    
    def __len__(self) -> int:
        """Return the current size of the buffer."""
        return self.size
    
    def is_full(self) -> bool:
        """Check if the buffer is full."""
        return self.size == self.capacity
    
    def clear(self) -> None:
        """Clear the buffer."""
        self.size = 0
        self.position = 0
        self.rng = np.random.RandomState(self.seed)


class PrioritizedReplayBuffer(ReplayBuffer):
    """
    Prioritized Experience Replay Buffer for DQN training.
    
    This buffer stores experiences with priorities and samples them
    according to their priority values, allowing the agent to focus
    on more important experiences.
    """
    
    def __init__(self, capacity: int, state_dim: int, action_dim: int, 
                 alpha: float = 0.6, beta: float = 0.4, seed: int = 42):
        """
        Initialize the prioritized replay buffer.
        
        Args:
            capacity: Maximum number of experiences to store
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            alpha: Priority exponent (0 = uniform, 1 = full prioritization)
            beta: Importance sampling exponent
            seed: Random seed for sampling
        """
        super().__init__(capacity, state_dim, action_dim, seed)
        self.alpha = alpha
        self.beta = beta
        self.priorities = np.zeros(capacity, dtype=np.float32)
        self.max_priority = 1.0
    
    def add(self, state: np.ndarray, action: int, reward: float, 
            next_state: np.ndarray, done: bool, priority: Optional[float] = None) -> None:
        """
        Add a new experience to the buffer with priority.
        
        Args:
            state: Current state
            action: Action taken
            reward: Reward received
            next_state: Next state after action
            done: Whether episode terminated
            priority: Priority of the experience (if None, uses max priority)
        """
        # Use max priority if not provided
        if priority is None:
            priority = self.max_priority
        
        # Store experience
        super().add(state, action, reward, next_state, done)
        
        # Store priority
        self.priorities[self.position - 1] = priority
        self.max_priority = max(self.max_priority, priority)
    
    def sample(self, batch_size: int) -> Tuple[np.ndarray, np.ndarray, np.ndarray, 
                                             np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """
        Sample a batch of experiences according to their priorities.
        
        Args:
            batch_size: Number of experiences to sample
            
        Returns:
            Tuple of (states, actions, rewards, next_states, dones, indices, weights)
        """
        if self.size < batch_size:
            raise ValueError(f"Cannot sample {batch_size} experiences from buffer of size {self.size}")
        
        # Calculate sampling probabilities
        priorities = self.priorities[:self.size]
        probabilities = priorities ** self.alpha
        probabilities /= probabilities.sum()
        
        # Sample indices according to probabilities
        indices = self.rng.choice(self.size, size=batch_size, p=probabilities, replace=False)
        
        # Calculate importance sampling weights
        weights = (self.size * probabilities[indices]) ** (-self.beta)
        weights /= weights.max()  # Normalize weights
        
        return (
            self.states[indices],
            self.actions[indices],
            self.rewards[indices],
            self.next_states[indices],
            self.dones[indices],
            indices,
            weights
        )

