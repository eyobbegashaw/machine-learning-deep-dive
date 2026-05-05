Reinforcement learning (RL) tackles the problem of an agent learning to make sequential decisions in an environment to maximize cumulative reward. Unlike supervised learning with its labeled examples, RL learns from delayed feedback—this is the fundamental challenge.

#### Detailed Notes (70%)

- **The RL Framework: MDP (Markov Decision Process)**
  - **State (S):** The current situation of the environment.
  - **Action (A):** What the agent can do.
  - **Transition Function P(s'|s, a):** Probability of reaching state `s'` from `s` by taking action `a`. In model-free RL, the agent doesn't know this.
  - **Reward Function R(s, a, s'):** Immediate scalar feedback.
  - **Policy π(a|s):** The agent's strategy—a mapping from states to action probabilities.
  - **Value Functions:**
    - **State-Value V(s):** Expected cumulative reward starting from state `s` and following policy π.
    - **Action-Value Q(s, a):** Expected cumulative reward starting from `s`, taking action `a`, then following policy π.
  - **The Goal:** Find the optimal policy π* that maximizes expected cumulative reward.

- **Two Fundamental Approaches:**
  - **Value-Based (Q-Learning, DQN):** Learn Q(s, a) for all state-action pairs. The policy is derived implicitly: `a* = argmax_a Q(s, a)`. Q-Learning is *off-policy* (learns the optimal Q regardless of the exploration policy).
  - **Policy-Based (REINFORCE, Actor-Critic):** Directly optimize the policy π(a|s). Handles continuous action spaces naturally. Actor-Critic methods combine both: the Actor learns the policy, the Critic learns the value function to provide a better learning signal.

- **Key Algorithms Every ML Practitioner Should Know:**
  - **Q-Learning (Tabular):** The foundation. Uses a table to store Q-values for every (state, action) pair. Update rule: `Q(s,a) ← Q(s,a) + α[r + γ·max_a' Q(s',a') - Q(s,a)]`. Only practical for small, discrete state spaces.
  - **Deep Q-Network (DQN):** Uses a neural network to approximate Q(s, a), enabling RL on high-dimensional state spaces (e.g., pixels). Key innovations:
    - **Experience Replay:** Store transitions in a buffer and sample batches randomly to break correlation.
    - **Target Network:** Maintain a separate, slowly-updated network for computing Q-targets, stabilizing training.
  - **Policy Gradient (REINFORCE):** Increases the probability of actions that led to high rewards. Unbiased but high variance.
  - **PPO (Proximal Policy Optimization):** The default choice for continuous control. Constrains policy updates to prevent catastrophic drops in performance. This is what OpenAI uses for most tasks.

- **The Exploration-Exploitation Dilemma:**
  - **Exploitation:** Choose the best known action (maximize immediate reward).
  - **Exploration:** Try unknown actions to discover potentially better strategies.
  - **ε-Greedy:** With probability ε, choose a random action; otherwise, choose the best. Decay ε over time.
  - **Upper Confidence Bound (UCB):** Choose actions based on Q-value + exploration bonus.
  - **Entropy Regularization (in Policy Gradients):** Add an entropy bonus to the loss to encourage exploration.

#### Code Example: Q-Learning from Scratch + Deep Q-Network Demo (30%)

We'll implement tabular Q-Learning on a classic grid world (FrozenLake), then demonstrate a simple Deep Q-Network on CartPole using a minimal implementation that reveals the core mechanics.

```python
import numpy as np
import matplotlib.pyplot as plt
from collections import deque
import random
import gymnasium as gym
from typing import List, Tuple
import warnings
warnings.filterwarnings('ignore')

# ============================================================================
# PART 1: TABULAR Q-LEARNING (FROZENLAKE)
# ============================================================================
print("=" * 60)
print("PART 1: TABULAR Q-LEARNING ON FROZENLAKE")
print("=" * 60)

class TabularQLearning:
    """Pure Q-Learning agent with ε-greedy exploration."""
    
    def __init__(self, n_states: int, n_actions: int, 
                 learning_rate: float = 0.1, gamma: float = 0.99,
                 epsilon_start: float = 1.0, epsilon_end: float = 0.01,
                 epsilon_decay: float = 0.9995):
        self.q_table = np.zeros((n_states, n_actions))
        self.lr = learning_rate
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.n_actions = n_actions
        
    def get_action(self, state: int, training: bool = True) -> int:
        """ε-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.n_actions)
        return np.argmax(self.q_table[state])
    
    def update(self, state: int, action: int, reward: float, 
               next_state: int, done: bool) -> None:
        """Q-Learning update rule."""
        if done:
            target = reward
        else:
            target = reward + self.gamma * np.max(self.q_table[next_state])
        
        td_error = target - self.q_table[state, action]
        self.q_table[state, action] += self.lr * td_error
    
    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)

# --- Training Loop ---
env = gym.make('FrozenLake-v1', is_slippery=True)
agent = TabularQLearning(
    n_states=env.observation_space.n,
    n_actions=env.action_space.n
)

n_episodes = 5000
episode_rewards = []
success_rates = []
window_size = 100

for episode in range(n_episodes):
    state, _ = env.reset()
    total_reward = 0
    done = False
    
    while not done:
        action = agent.get_action(state, training=True)
        next_state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        
        agent.update(state, action, reward, next_state, terminated)
        state = next_state
        total_reward += reward
    
    episode_rewards.append(total_reward)
    agent.decay_epsilon()
    
    # Track rolling success rate
    if episode >= window_size:
        success_rate = np.mean(episode_rewards[-window_size:])
        success_rates.append(success_rate)

print(f"Final Success Rate (last 100 episodes): {success_rates[-1]:.2%}")
print(f"Q-table shape: {agent.q_table.shape}")
print(f"Sample Q-values for state 0: {agent.q_table[0]}")

# --- Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(16, 4))

# Plot 1: Episode Rewards
axes[0].plot(episode_rewards, alpha=0.3, color='blue', label='Raw')
axes[0].plot(np.convolve(episode_rewards, np.ones(100)/100, mode='valid'), 
            color='red', lw=2, label='Moving Avg (100)')
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Reward')
axes[0].set_title('Q-Learning: Episode Rewards')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Success Rate
axes[1].plot(success_rates, color='green', lw=2)
axes[1].axhline(y=0.8, color='red', linestyle='--', alpha=0.5, label='80% threshold')
axes[1].set_xlabel('Episode (from 100)')
axes[1].set_ylabel('Success Rate')
axes[1].set_title('Rolling Success Rate (Window=100)')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

# Plot 3: Q-Value Heatmap (Policy Visualization)
axes[2].imshow(agent.q_table, aspect='auto', cmap='YlOrRd')
axes[2].set_xlabel('Action (0=Left, 1=Down, 2=Right, 3=Up)')
axes[2].set_ylabel('State')
axes[2].set_title('Q-Table Heatmap')
plt.colorbar(axes[2].images[0], ax=axes[2], label='Q-Value')

plt.suptitle('Tabular Q-Learning on FrozenLake', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ============================================================================
# PART 2: SIMPLE DEEP Q-NETWORK (CARTPOLE)
# ============================================================================
print("\n" + "=" * 60)
print("PART 2: DEEP Q-NETWORK ON CARTPOLE")
print("=" * 60)

# Minimal neural network (using numpy for transparency, no PyTorch/TF)
class SimpleNeuralNetwork:
    """Minimal 2-layer neural network for DQN (no autograd - manual backprop)."""
    
    def __init__(self, input_size: int, hidden_size: int, output_size: int, lr: float = 0.001):
        # He initialization
        self.W1 = np.random.randn(input_size, hidden_size) * np.sqrt(2.0 / input_size)
        self.b1 = np.zeros(hidden_size)
        self.W2 = np.random.randn(hidden_size, output_size) * np.sqrt(2.0 / hidden_size)
        self.b2 = np.zeros(output_size)
        self.lr = lr
        
        # For backprop
        self.hidden = None
        self.output = None
        self.input = None
    
    def forward(self, X: np.ndarray) -> np.ndarray:
        """Forward pass with ReLU hidden and linear output."""
        self.input = X.copy()
        z1 = X @ self.W1 + self.b1
        self.hidden = np.maximum(0, z1)  # ReLU
        self.output = self.hidden @ self.W2 + self.b2
        return self.output
    
    def backward(self, grad_output: np.ndarray) -> None:
        """Backward pass computing gradients and updating weights."""
        batch_size = grad_output.shape[0]
        
        # Gradients for layer 2
        dW2 = self.hidden.T @ grad_output / batch_size
        db2 = np.sum(grad_output, axis=0) / batch_size
        grad_hidden = grad_output @ self.W2.T
        
        # ReLU backward
        grad_hidden[self.hidden <= 0] = 0
        
        # Gradients for layer 1
        dW1 = self.input.T @ grad_hidden / batch_size
        db1 = np.sum(grad_hidden, axis=0) / batch_size
        
        # Update weights (gradient descent)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

class DQNAgent:
    """Deep Q-Network agent with experience replay and target network."""
    
    def __init__(self, state_dim: int, action_dim: int, 
                 hidden_dim: int = 64, lr: float = 0.001,
                 gamma: float = 0.99, epsilon_start: float = 1.0,
                 epsilon_end: float = 0.01, epsilon_decay: float = 0.995,
                 batch_size: int = 32, buffer_capacity: int = 10000,
                 target_update_freq: int = 100):
        
        # Online network (for action selection and gradient update)
        self.online_net = SimpleNeuralNetwork(state_dim, hidden_dim, action_dim, lr)
        # Target network (for computing stable Q-targets)
        self.target_net = SimpleNeuralNetwork(state_dim, hidden_dim, action_dim, lr)
        self._copy_weights()  # Initialize with same weights
        
        self.action_dim = action_dim
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update_freq = target_update_freq
        
        # Experience replay buffer
        self.replay_buffer = deque(maxlen=buffer_capacity)
        self.training_steps = 0
    
    def _copy_weights(self):
        """Copy online weights to target network."""
        self.target_net.W1 = self.online_net.W1.copy()
        self.target_net.b1 = self.online_net.b1.copy()
        self.target_net.W2 = self.online_net.W2.copy()
        self.target_net.b2 = self.online_net.b2.copy()
    
    def get_action(self, state: np.ndarray, training: bool = True) -> int:
        """ε-greedy action selection."""
        if training and np.random.random() < self.epsilon:
            return np.random.randint(self.action_dim)
        
        state_batch = state.reshape(1, -1)
        q_values = self.online_net.forward(state_batch)
        return np.argmax(q_values[0])
    
    def store_transition(self, state: np.ndarray, action: int, 
                         reward: float, next_state: np.ndarray, done: bool):
        """Add experience to replay buffer."""
        self.replay_buffer.append((state, action, reward, next_state, done))
    
    def train_step(self) -> float:
        """Perform one training step using a random batch from replay buffer."""
        if len(self.replay_buffer) < self.batch_size:
            return 0.0
        
        # Sample batch
        batch = random.sample(self.replay_buffer, self.batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        
        states = np.array(states)
        next_states = np.array(next_states)
        
        # Current Q-values from online network
        current_q = self.online_net.forward(states)
        
        # Target Q-values using target network (Double DQN variant)
        next_q_online = self.online_net.forward(next_states)
        next_q_target = self.target_net.forward(next_states)
        
        # Double DQN: select action using online network, evaluate using target network
        best_actions = np.argmax(next_q_online, axis=1)
        target_q = current_q.copy()
        
        for i in range(self.batch_size):
            if dones[i]:
                target_q[i, actions[i]] = rewards[i]
            else:
                target_q[i, actions[i]] = rewards[i] + self.gamma * next_q_target[i, best_actions[i]]
        
        # Compute loss gradient: dL/dQ = (Q - target)
        grad = (current_q - target_q) / self.batch_size
        
        # Backward pass and weight update
        self.online_net.backward(grad)
        
        # Update target network periodically
        self.training_steps += 1
        if self.training_steps % self.target_update_freq == 0:
            self._copy_weights()
        
        # Decay epsilon
        self.epsilon = max(self.epsilon_end, self.epsilon * self.epsilon_decay)
        
        return np.mean((current_q - target_q) ** 2)  # Return loss
    
    def train_episode(self, env: gym.Env, max_steps: int = 500) -> float:
        """Train for one episode with experience replay."""
        state, _ = env.reset()
        total_reward = 0
        
        for step in range(max_steps):
            action = self.get_action(state, training=True)
            next_state, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            
            self.store_transition(state, action, reward, next_state, done)
            loss = self.train_step()
            
            state = next_state
            total_reward += reward
            
            if done:
                break
        
        return total_reward

# --- DQN Training ---
env_cartpole = gym.make('CartPole-v1')
state_dim = env_cartpole.observation_space.shape[0]
action_dim = env_cartpole.action_space.n

dqn_agent = DQNAgent(
    state_dim=state_dim, action_dim=action_dim, hidden_dim=64,
    lr=0.001, gamma=0.99, epsilon_decay=0.995,
    batch_size=64, buffer_capacity=20000, target_update_freq=200
)

n_dqn_episodes = 500
dqn_rewards = []
best_reward = 0

for episode in range(n_dqn_episodes):
    total_reward = dqn_agent.train_episode(env_cartpole)
    dqn_rewards.append(total_reward)
    best_reward = max(best_reward, total_reward)
    
    if (episode + 1) % 50 == 0:
        avg_reward = np.mean(dqn_rewards[-50:])
        print(f"Episode {episode+1}: Avg Reward (last 50) = {avg_reward:.1f}, "
              f"Best = {best_reward}, ε = {dqn_agent.epsilon:.3f}")

env_cartpole.close()

# --- DQN Visualization ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: Training Rewards
axes[0].plot(dqn_rewards, alpha=0.4, color='blue', label='Episode Reward')
moving_avg = np.convolve(dqn_rewards, np.ones(30)/30, mode='valid')
axes[0].plot(range(29, len(dqn_rewards)), moving_avg, color='red', lw=2, label='30-Episode Avg')
axes[0].axhline(y=475, color='green', linestyle='--', alpha=0.7, label='"Solved" Threshold (475)')
axes[0].set_xlabel('Episode')
axes[0].set_ylabel('Total Reward')
axes[0].set_title('DQN Training Progress on CartPole')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Plot 2: Epsilon Decay
axes[1].plot([dqn_agent.epsilon_end + (1.0 - dqn_agent.epsilon_end) * (dqn_agent.epsilon_decay ** i) 
              for i in range(n_dqn_episodes)], color='purple', lw=2)
axes[1].set_xlabel('Episode')
axes[1].set_ylabel('Epsilon (Exploration Rate)')
axes[1].set_title('ε-Greedy Exploration Decay')
axes[1].grid(True, alpha=0.3)

plt.suptitle('Deep Q-Network (DQN) on CartPole', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- Compare Q-Learning Schedules ---
fig, ax = plt.subplots(figsize=(10, 5))
decay_rates = [0.99, 0.995, 0.999, 0.9995]
for rate in decay_rates:
    eps_values = [1.0 * (rate ** i) for i in range(2000)]
    ax.plot(eps_values, label=f'Decay={rate}')
ax.set_xlabel('Episode')
ax.set_ylabel('Epsilon')
ax.set_title('Effect of Epsilon Decay Rate on Exploration', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3)
plt.show()

print(f"\nBest DQN Reward: {best_reward}")
print(f"CartPole 'solved' threshold: 475")
print(f"Note: For production RL, use Stable-Baselines3, RLlib, or similar frameworks,")
print(f"not from-scratch implementations. This code is for understanding, not deployment.")
```

**Senior Developer Insight:** The tabular Q-Learning code demystifies the core algorithm—it's literally a lookup table being updated by temporal difference errors. The Q-table heatmap reveals the agent's learned strategy. The DQN implementation shows the two critical innovations that made deep RL work: **experience replay** (breaking temporal correlation by sampling random batches) and **target networks** (stabilizing the Q-target by using a delayed copy of the network). The epsilon decay curves demonstrate why tuning the exploration schedule is critical—decay too fast (0.99) and the agent doesn't explore enough; decay too slow (0.9995) and it takes thousands of episodes to exploit its knowledge. In production, I use Stable-Baselines3 or Ray RLlib—these handle the complex implementation details (gradient clipping, prioritized replay, noisy nets) that separate research code from production systems. However, understanding this from-scratch code is essential for debugging when those libraries inevitably fail in unexpected ways.

---