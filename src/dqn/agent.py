"""
DQN Agent implementation with JAX acceleration.
This module contains the core DQN algorithm with JIT-compiled training step
for maximum performance.
"""

from typing import Any, Dict, Tuple

import jax
import jax.numpy as jnp
import numpy as np
import optax

from .network import DQNNetwork
from .replay_buffer import ReplayBuffer


class DQNAgent:
    """
    Deep Q-Network (DQN) Agent with JAX acceleration.
    
    This agent implements the DQN algorithm with experience replay,
    target network, and epsilon-greedy exploration. The training step
    is JIT-compiled for maximum performance.
    """
    
    def __init__(self, state_dim: int, action_dim: int, 
                 learning_rate: float = 1e-3,
                 gamma: float = 0.99,
                 epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01,
                 epsilon_decay: int = 1000,
                 target_update_freq: int = 100,
                 hidden_dims: Tuple[int, ...] = (256, 256),
                 seed: int = 42):
        """
        Initialize the DQN agent.
        
        Args:
            state_dim: Dimension of the state space
            action_dim: Dimension of the action space
            learning_rate: Learning rate for the optimizer
            gamma: Discount factor for future rewards
            epsilon_start: Initial exploration rate
            epsilon_end: Final exploration rate
            epsilon_decay: Number of steps to decay epsilon
            target_update_freq: Frequency of target network updates
            hidden_dims: Hidden layer dimensions
            seed: Random seed
        """
        self.state_dim = state_dim
        self.action_dim = action_dim
        self.learning_rate = learning_rate
        self.gamma = gamma
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.target_update_freq = target_update_freq
        self.seed = seed
        
        # Initialize networks
        self.q_network = DQNNetwork(state_dim, action_dim, hidden_dims)
        self.target_network = DQNNetwork(state_dim, action_dim, hidden_dims)
        
        # Copy parameters to target network
        self.target_network.params = self.target_network.copy_params(self.q_network.params)
        
        # Initialize optimizer
        self.optimizer = optax.adam(learning_rate)
        self.optimizer_state = self.optimizer.init(self.q_network.params)
        
        # Training state
        self.step_count = 0
        self.episode_count = 0
        
        # Compile the training step
        self._compile_training_step()
    
    def _compile_training_step(self):
        """Compile the training step with JIT for maximum performance."""
        self._training_step_jit = jax.jit(self._training_step)
    
    def _training_step(self, q_params: Dict, target_params: Dict, 
                       optimizer_state: optax.OptState,
                       states: jnp.ndarray, actions: jnp.ndarray, 
                       rewards: jnp.ndarray, next_states: jnp.ndarray, 
                       dones: jnp.ndarray) -> Tuple[Dict, optax.OptState, jnp.ndarray]:
        """
        Single training step for the DQN agent.
        
        This function is JIT-compiled for maximum performance.
        
        Args:
            q_params: Q-network parameters
            target_params: Target network parameters
            optimizer_state: Optimizer state
            states: Batch of states
            actions: Batch of actions
            rewards: Batch of rewards
            next_states: Batch of next states
            dones: Batch of done flags
            
        Returns:
            Tuple of (updated_q_params, updated_optimizer_state, loss)
        """
        def loss_fn(params):
            # Current Q-values
            q_values = self.q_network.get_q_values(params, states)
            q_values = jnp.take_along_axis(q_values, actions[:, None], axis=1).squeeze()
            
            # Target Q-values from target network
            next_q_values = self.target_network.get_q_values(target_params, next_states)
            next_q_values = jnp.max(next_q_values, axis=1)
            
            # Compute targets
            targets = rewards + self.gamma * next_q_values * (1 - dones)
            
            # Compute TD loss
            td_errors = q_values - targets
            loss = jnp.mean(td_errors ** 2)
            
            return loss, td_errors
        
        # Compute gradients
        (loss, td_errors), grads = jax.value_and_grad(loss_fn, has_aux=True)(q_params)
        
        # Update parameters
        updates, new_optimizer_state = self.optimizer.update(grads, optimizer_state, q_params)
        new_q_params = optax.apply_updates(q_params, updates)
        
        return new_q_params, new_optimizer_state, loss
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        """
        Get action using epsilon-greedy policy.
        
        Args:
            state: Current state
            training: Whether in training mode (affects exploration)
            
        Returns:
            Action to take
        """
        if training:
            # Calculate current epsilon
            epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                     np.exp(-self.step_count / self.epsilon_decay)
        else:
            epsilon = 0.0  # No exploration during evaluation
        
        # Convert to JAX array
        state_jax = jnp.array(state[None, :])
        
        # Get action from network
        action = self.q_network.get_action(self.q_network.params, state_jax, epsilon)
        
        return int(action[0])
    
    def train_step(self, replay_buffer: ReplayBuffer, batch_size: int = 32) -> float:
        """
        Perform one training step.
        
        Args:
            replay_buffer: Experience replay buffer
            batch_size: Batch size for training
            
        Returns:
            Training loss
        """
        if len(replay_buffer) < batch_size:
            return 0.0
        
        # Sample batch from replay buffer
        states, actions, rewards, next_states, dones = replay_buffer.sample(batch_size)
        
        # Convert to JAX arrays
        states_jax = jnp.array(states)
        actions_jax = jnp.array(actions)
        rewards_jax = jnp.array(rewards)
        next_states_jax = jnp.array(next_states)
        dones_jax = jnp.array(dones)
        
        # Perform training step
        new_params, new_optimizer_state, loss = self._training_step_jit(
            self.q_network.params,
            self.target_network.params,
            self.optimizer_state,
            states_jax,
            actions_jax,
            rewards_jax,
            next_states_jax,
            dones_jax
        )
        
        # Update parameters
        self.q_network.params = new_params
        self.optimizer_state = new_optimizer_state
        
        # Update target network if needed
        if self.step_count % self.target_update_freq == 0:
            self.target_network.params = self.target_network.copy_params(self.q_network.params)
        
        self.step_count += 1
        
        return float(loss)
    
    def save_checkpoint(self, filepath: str) -> None:
        """
        Save agent checkpoint.
        
        Args:
            filepath: Path to save checkpoint
        """
        checkpoint = {
            'q_network_params': self.q_network.params,
            'target_network_params': self.target_network.params,
            'optimizer_state': self.optimizer_state,
            'step_count': self.step_count,
            'episode_count': self.episode_count
        }
        
        # Save using numpy (for now, can be upgraded to orbax later)
        np.save(filepath, checkpoint)
    
    def load_checkpoint(self, filepath: str) -> None:
        """
        Load agent checkpoint.
        
        Args:
            filepath: Path to load checkpoint from
        """
        checkpoint = np.load(filepath, allow_pickle=True).item()
        
        self.q_network.params = checkpoint['q_network_params']
        self.target_network.params = checkpoint['target_network_params']
        self.optimizer_state = checkpoint['optimizer_state']
        self.step_count = checkpoint['step_count']
        self.episode_count = checkpoint['episode_count']
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get agent information.
        
        Returns:
            Dictionary with agent information
        """
        epsilon = self.epsilon_end + (self.epsilon_start - self.epsilon_end) * \
                 np.exp(-self.step_count / self.epsilon_decay)
        
        return {
            'step_count': self.step_count,
            'episode_count': self.episode_count,
            'epsilon': epsilon,
            'learning_rate': self.learning_rate,
            'gamma': self.gamma
        }

