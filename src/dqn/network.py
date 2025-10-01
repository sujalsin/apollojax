"""
Q-Network implementation using Flax for the DQN agent.
This module defines the neural network architecture that will learn
to approximate the Q-function for the LunarLander environment.
"""

from typing import Callable, Tuple

import flax.linen as nn
import jax
import jax.numpy as jnp
import numpy as np


class QNetwork(nn.Module):
    """
    Deep Q-Network (DQN) implementation using Flax.
    
    This network takes the environment state as input and outputs
    Q-values for each possible action. The architecture is a simple
    Multi-Layer Perceptron (MLP) with ReLU activations.
    """
    
    action_dim: int
    hidden_dims: Tuple[int, ...] = (256, 256)
    activation: Callable = nn.relu
    
    def setup(self):
        """Initialize the network layers."""
        # Create hidden layers
        self.layers = []
        for hidden_dim in self.hidden_dims:
            self.layers.append(nn.Dense(hidden_dim))
        
        # Output layer for Q-values
        self.output_layer = nn.Dense(self.action_dim)
    
    def __call__(self, state: jnp.ndarray) -> jnp.ndarray:
        """
        Forward pass through the network.
        
        Args:
            state: Environment state (batch_size, state_dim)
            
        Returns:
            Q-values for each action (batch_size, action_dim)
        """
        x = state
        
        # Pass through hidden layers
        for layer in self.layers:
            x = layer(x)
            x = self.activation(x)
        
        # Output Q-values
        q_values = self.output_layer(x)
        return q_values


class DQNNetwork:
    """
    Wrapper class for the Q-Network that provides convenient methods
    for initialization, forward pass, and parameter management.
    """
    
    def __init__(self, state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...] = (256, 256)):
        """
        Initialize the DQN network.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            hidden_dims: Tuple of hidden layer dimensions
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.hidden_dims = hidden_dims
        
        # Create the network
        self.network = QNetwork(
            action_dim=action_dim,
            hidden_dims=hidden_dims
        )
        
        # Initialize parameters
        self.params = None
        self._initialize_params()
    
    def _initialize_params(self):
        """Initialize network parameters with random values."""
        dummy_state = jnp.zeros((1, self.state_dim))
        self.params = self.network.init(jax.random.PRNGKey(42), dummy_state)
    
    def get_q_values(self, params: dict, state: jnp.ndarray) -> jnp.ndarray:
        """
        Get Q-values for a given state.
        
        Args:
            params: Network parameters
            state: State tensor (batch_size, state_dim)
            
        Returns:
            Q-values (batch_size, action_dim)
        """
        return self.network.apply(params, state)
    
    def get_action(self, params: dict, state: jnp.ndarray, epsilon: float = 0.0) -> jnp.ndarray:
        """
        Get action using epsilon-greedy policy.
        
        Args:
            params: Network parameters
            state: State tensor (batch_size, state_dim)
            epsilon: Exploration rate (0.0 = greedy, 1.0 = random)
            
        Returns:
            Actions (batch_size,)
        """
        q_values = self.get_q_values(params, state)
        
        # Epsilon-greedy action selection
        random_actions = jax.random.randint(
            jax.random.PRNGKey(0), 
            shape=(state.shape[0],), 
            minval=0, 
            maxval=self.action_dim
        )
        greedy_actions = jnp.argmax(q_values, axis=-1)
        
        # Choose between random and greedy actions
        actions = jnp.where(
            jax.random.uniform(jax.random.PRNGKey(0), shape=(state.shape[0],)) < epsilon,
            random_actions,
            greedy_actions
        )
        
        return actions
    
    def copy_params(self, source_params: dict) -> dict:
        """
        Create a copy of network parameters.
        
        Args:
            source_params: Source parameters to copy
            
        Returns:
            Copy of the parameters
        """
        return jax.tree_map(lambda x: x.copy(), source_params)


def create_network(state_dim: int, action_dim: int, hidden_dims: Tuple[int, ...] = (256, 256)) -> DQNNetwork:
    """
    Factory function to create a DQN network.
    
    Args:
        state_dim: Dimension of the state space
        action_dim: Dimension of the action space
        hidden_dims: Tuple of hidden layer dimensions
        
    Returns:
        Initialized DQN network
    """
    return DQNNetwork(state_dim, action_dim, hidden_dims)

