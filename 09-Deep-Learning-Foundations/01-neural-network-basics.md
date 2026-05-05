A neural network is a chain of differentiable transformations. Understanding the forward pass (computation) and backward pass (gradient flow) is the foundation for everything from simple MLPs to GPT-4.

#### Detailed Notes (70%)

- **The Artificial Neuron: Building Block of Deep Learning**
  - A single neuron computes: `y = σ(w·x + b)` where `w` is the weight vector, `x` is the input, `b` is the bias, and `σ` is a non-linear activation function.
  - Without the activation function, stacking neurons would just be a series of linear transformations—equivalent to a single linear layer. Non-linearity is what gives neural networks their expressive power.
  - **Bias term:** Allows the neuron to fire even when all inputs are zero. Without biases, the decision boundary always passes through the origin.

- **The Multi-Layer Perceptron (MLP): Stacking Neurons**
  - **Input Layer:** Passes raw features to the network. Not really a "layer" in the computational sense.
  - **Hidden Layers:** Where learning happens. Each hidden layer learns increasingly abstract representations. Early layers learn low-level patterns (edges in images); deeper layers learn high-level concepts (faces, objects).
  - **Output Layer:** Produces the final prediction. Architecture depends on the task: linear for regression, sigmoid for binary classification, softmax for multi-class.
  - **Universal Approximation Theorem:** A single hidden layer with enough neurons can approximate any continuous function. However, deep networks (many layers) are exponentially more parameter-efficient than wide networks (one fat layer).

- **The Forward Pass: Computing Predictions**
  - Matrix form: `Z[l] = W[l]·A[l-1] + b[l]`, then `A[l] = σ(Z[l])`.
  - The entire network is a composition of functions: `ŷ = f_L ∘ f_{L-1} ∘ ... ∘ f_1(x)`.
  - **Batch processing:** Modern training uses mini-batches. The input `X` has shape `(batch_size, input_dim)`. This parallelism is what GPUs exploit.

- **The Backward Pass (Backpropagation): The Heart of Learning**
  - **Chain rule applied recursively:** Compute `∂L/∂W[l]` by propagating gradients from the output layer backward.
  - For each layer: receive gradient of loss w.r.t. layer output (`∂L/∂A[l]`), compute gradient w.r.t. pre-activation (`∂L/∂Z[l]` = `∂L/∂A[l] * σ'(Z[l])`), then compute gradients w.r.t. weights (`∂L/∂W[l]` = `∂L/∂Z[l] · A[l-1]^T`) and biases (`∂L/∂b[l]` = sum of `∂L/∂Z[l]` across batch).
  - **Gradient flow:** The backward pass shows why deep networks were hard to train before modern techniques. Gradients can **vanish** (become exponentially small in early layers, preventing learning) or **explode** (become huge, causing unstable updates).

- **Gradient Descent Variants for Neural Networks:**
  - **SGD with Momentum:** Accumulates a velocity vector: `v = βv - η∇L`, `W = W + v`. Smooths out oscillations and accelerates in consistent directions.
  - **Adam (Adaptive Moment Estimation):** Combines momentum with adaptive per-parameter learning rates based on historical gradient magnitudes. The default optimizer for most tasks. Key hyperparameters: `lr` (learning rate), `β₁` (momentum decay, typically 0.9), `β₂` (RMS decay, typically 0.999).
  - **Learning Rate Scheduling:** Decaying the learning rate during training is often crucial for convergence. Strategies: step decay, cosine annealing, reduce-on-plateau. A well-tuned schedule can be the difference between a model that trains and one that doesn't.

#### Code Example: Neural Network from Scratch with Full Backpropagation (30%)

We'll implement a complete 2-layer neural network using only NumPy, manually deriving and implementing the forward and backward passes. This demystifies what PyTorch's autograd does automatically.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_moons, make_circles
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ===========================
# 1. MANUAL NEURAL NETWORK IMPLEMENTATION
# ===========================
class NeuralNetworkFromScratch:
    """
    2-layer neural network with manual forward/backward passes.
    Architecture: Input → Hidden (ReLU) → Output (Sigmoid)
    """
    def __init__(self, input_dim, hidden_dim, output_dim=1, seed=42):
        np.random.seed(seed)
        # He initialization (good for ReLU)
        self.W1 = np.random.randn(input_dim, hidden_dim) * np.sqrt(2.0 / input_dim)
        self.b1 = np.zeros((1, hidden_dim))
        self.W2 = np.random.randn(hidden_dim, output_dim) * np.sqrt(2.0 / hidden_dim)
        self.b2 = np.zeros((1, output_dim))
        
        # Storage for forward pass values (needed for backprop)
        self.cache = {}
    
    def sigmoid(self, z):
        """Sigmoid activation with clipping for numerical stability."""
        z = np.clip(z, -500, 500)
        return 1 / (1 + np.exp(-z))
    
    def sigmoid_derivative(self, a):
        """Derivative of sigmoid given the activation (not the pre-activation)."""
        return a * (1 - a)
    
    def relu(self, z):
        return np.maximum(0, z)
    
    def relu_derivative(self, z):
        return (z > 0).astype(float)
    
    def forward(self, X):
        """Forward pass: stores intermediate values for backprop."""
        self.cache['X'] = X
        
        # Layer 1: Linear + ReLU
        Z1 = X @ self.W1 + self.b1
        A1 = self.relu(Z1)
        self.cache['Z1'] = Z1
        self.cache['A1'] = A1
        
        # Layer 2: Linear + Sigmoid
        Z2 = A1 @ self.W2 + self.b2
        A2 = self.sigmoid(Z2)
        self.cache['Z2'] = Z2
        self.cache['A2'] = A2
        
        return A2
    
    def backward(self, y_true):
        """
        Backward pass: computes gradients using the chain rule.
        Loss = Binary Cross-Entropy: -[y log(ŷ) + (1-y) log(1-ŷ)]
        """
        m = y_true.shape[0]  # Batch size
        A2 = self.cache['A2']
        A1 = self.cache['A1']
        X = self.cache['X']
        
        # Gradient of loss w.r.t. output (A2)
        # dL/dA2 = -(y/A2 - (1-y)/(1-A2))
        # dL/dZ2 = dL/dA2 * dA2/dZ2 = A2 - y  (beautiful simplification for sigmoid + BCE)
        dZ2 = A2 - y_true.reshape(-1, 1)
        
        # Gradients for Layer 2
        dW2 = (A1.T @ dZ2) / m
        db2 = np.sum(dZ2, axis=0, keepdims=True) / m
        
        # Gradient flowing back to Layer 1
        dA1 = dZ2 @ self.W2.T
        dZ1 = dA1 * self.relu_derivative(self.cache['Z1'])
        
        # Gradients for Layer 1
        dW1 = (X.T @ dZ1) / m
        db1 = np.sum(dZ1, axis=0, keepdims=True) / m
        
        return {'dW1': dW1, 'db1': db1, 'dW2': dW2, 'db2': db2}
    
    def update_params(self, grads, learning_rate):
        """Gradient descent update."""
        self.W1 -= learning_rate * grads['dW1']
        self.b1 -= learning_rate * grads['db1']
        self.W2 -= learning_rate * grads['dW2']
        self.b2 -= learning_rate * grads['db2']
    
    def compute_loss(self, y_true, y_pred):
        """Binary cross-entropy loss."""
        y_pred = np.clip(y_pred, 1e-15, 1 - 1e-15)  # Avoid log(0)
        return -np.mean(y_true * np.log(y_pred) + (1 - y_true) * np.log(1 - y_pred))
    
    def predict(self, X, threshold=0.5):
        return (self.forward(X) >= threshold).astype(int).ravel()
    
    def predict_proba(self, X):
        return self.forward(X).ravel()
    
    def train(self, X, y, learning_rate=0.1, epochs=1000, verbose=True):
        """Full training loop."""
        loss_history = []
        
        for epoch in range(epochs):
            # Forward
            y_pred = self.forward(X)
            
            # Loss
            loss = self.compute_loss(y, y_pred)
            loss_history.append(loss)
            
            # Backward
            grads = self.backward(y)
            
            # Update
            self.update_params(grads, learning_rate)
            
            if verbose and epoch % 200 == 0:
                acc = np.mean(self.predict(X) == y)
                print(f"Epoch {epoch:4d}: Loss = {loss:.4f}, Train Acc = {acc:.4f}")
        
        return loss_history

# ===========================
# 2. VISUALIZATION OF DECISION BOUNDARIES
# ===========================
# Generate non-linear data
X, y = make_moons(n_samples=500, noise=0.2, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Compare architectures
architectures = [
    (2, 'Single Neuron (Logistic Reg)', []),      # No hidden layer = linear
    (5, 'Hidden=5', [5]),
    (20, 'Hidden=20', [20]),
    (50, 'Hidden=50', [50]),
    (10, '2 Hidden (10, 5)', [10, 5]),
]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))
axes = axes.ravel()

# Single neuron baseline (linear decision boundary)
from sklearn.linear_model import LogisticRegression
lr = LogisticRegression()
lr.fit(X_train, y_train)

h = 0.05
x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
xx, yy = np.meshgrid(np.arange(x_min, x_max, h), np.arange(y_min, y_max, h))

# Plot linear baseline
Z_lr = lr.predict(np.c_[xx.ravel(), yy.ravel()])
Z_lr = Z_lr.reshape(xx.shape)
axes[0].contourf(xx, yy, Z_lr, alpha=0.3, cmap='RdYlBu', levels=[-0.5, 0.5, 1.5])
axes[0].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='k', s=20)
axes[0].set_title('Linear Model (No Hidden Layer)\nBaseline', fontweight='bold')
axes[0].set_xticks([]); axes[0].set_yticks([])

# Train and plot neural networks with different architectures
for idx, (hidden, name, hidden_layers) in enumerate(architectures[1:], 1):
    if len(hidden_layers) == 1:
        nn = NeuralNetworkFromScratch(2, hidden_layers[0], seed=42)
    else:
        # For demo, we only implemented 1 hidden layer class
        # In practice, use the multi-layer version
        nn = NeuralNetworkFromScratch(2, hidden_layers[0], seed=42)
    
    loss_hist = nn.train(X_train, y_train, learning_rate=0.8, epochs=2000, verbose=False)
    test_acc = np.mean(nn.predict(X_test) == y_test)
    
    Z_nn = nn.predict(np.c_[xx.ravel(), yy.ravel()])
    Z_nn = Z_nn.reshape(xx.shape)
    
    axes[idx].contourf(xx, yy, Z_nn, alpha=0.3, cmap='RdYlBu', levels=[-0.5, 0.5, 1.5])
    axes[idx].scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='k', s=20)
    axes[idx].set_title(f'{name}\nTest Acc: {test_acc:.3f}', fontweight='bold')
    axes[idx].set_xticks([]); axes[idx].set_yticks([])

# Plot training curves comparison
ax_loss = axes[5]
for hidden, name, _ in architectures[1:]:
    if isinstance(hidden, int):
        nn = NeuralNetworkFromScratch(2, hidden, seed=42)
        loss_hist = nn.train(X_train, y_train, learning_rate=0.3, epochs=500, verbose=False)
        ax_loss.plot(loss_hist, lw=2, label=f'{name}')
ax_loss.set_xlabel('Epoch')
ax_loss.set_ylabel('Loss')
ax_loss.set_title('Training Loss Curves', fontweight='bold')
ax_loss.legend()
ax_loss.set_yscale('log')
ax_loss.grid(True, alpha=0.3)

plt.suptitle('Neural Network Decision Boundaries: From Linear to Non-Linear', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 3. GRADIENT FLOW VISUALIZATION
# ===========================
print("\n" + "=" * 60)
print("GRADIENT FLOW ANALYSIS")
print("=" * 60)

class DeepNetworkForAnalysis:
    """Deep network to study gradient flow through many layers."""
    def __init__(self, layer_sizes, activation='relu'):
        self.layer_sizes = layer_sizes
        self.activation = activation
        self.weights = []
        self.biases = []
        
        for i in range(len(layer_sizes) - 1):
            W = np.random.randn(layer_sizes[i], layer_sizes[i+1]) * 0.1
            b = np.zeros((1, layer_sizes[i+1]))
            self.weights.append(W)
            self.biases.append(b)
    
    def forward(self, X):
        cache = {'A0': X}
        A = X
        for l, (W, b) in enumerate(zip(self.weights, self.biases)):
            Z = A @ W + b
            if l == len(self.weights) - 1:
                A = Z  # Linear output
            elif self.activation == 'relu':
                A = np.maximum(0, Z)
            elif self.activation == 'sigmoid':
                A = 1 / (1 + np.exp(-np.clip(Z, -500, 500)))
            elif self.activation == 'tanh':
                A = np.tanh(Z)
            cache[f'Z{l+1}'] = Z
            cache[f'A{l+1}'] = A
        return A, cache
    
    def gradient_norms(self, X, y):
        """Compute gradient norms for each layer (backward pass)."""
        # Forward pass
        A_final, cache = self.forward(X)
        n_layers = len(self.weights)
        
        # Output gradient (MSE loss)
        dZ = (A_final - y.reshape(-1, 1)) / X.shape[0]
        grad_norms = []
        
        for l in reversed(range(n_layers)):
            A_prev = cache[f'A{l}']  # A0 is input
            Z_curr = cache[f'Z{l+1}']
            
            dW = A_prev.T @ dZ
            grad_norms.insert(0, np.linalg.norm(dW))
            
            if l > 0:  # Backpropagate through hidden layers
                dA = dZ @ self.weights[l].T
                if self.activation == 'relu':
                    dZ = dA * (Z_curr > 0).astype(float)
                elif self.activation == 'sigmoid':
                    s = 1 / (1 + np.exp(-np.clip(Z_curr, -500, 500)))
                    dZ = dA * s * (1 - s)
                elif self.activation == 'tanh':
                    dZ = dA * (1 - np.tanh(Z_curr)**2)
        
        return np.array(grad_norms)

# Analyze gradient flow for different activation functions
X_rand = np.random.randn(100, 50)
y_rand = np.random.randn(100, 1)

fig, axes = plt.subplots(1, 3, figsize=(16, 5))
activations = ['sigmoid', 'tanh', 'relu']

for ax, act in zip(axes, activations):
    # Vary network depth
    depths = [3, 6, 10, 15, 20]
    for depth in depths:
        layer_sizes = [50] + [50] * (depth - 1) + [1]
        network = DeepNetworkForAnalysis(layer_sizes, activation=act)
        grad_norms = network.gradient_norms(X_rand, y_rand)
        ax.plot(range(1, len(grad_norms) + 1), grad_norms, 'o-', 
                label=f'Depth={depth}', markersize=4, lw=1.5)
    
    ax.set_xlabel('Layer Index (1 = first hidden)')
    ax.set_ylabel('Gradient Norm')
    ax.set_title(f'{act.upper()} Activation\nGradient Flow', fontweight='bold')
    ax.set_yscale('log')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.3)

plt.suptitle('Vanishing Gradient Problem: Why ReLU Revolutionized Deep Learning', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("""
Key Insight:
  - Sigmoid/Tanh: Gradients shrink exponentially in early layers → VANISHING GRADIENT
  - ReLU: Gradient norm stays relatively stable across layers → DEEP NETWORKS POSSIBLE
  - This is why ReLU was the breakthrough that enabled training very deep networks
""")
```

**Senior Developer Insight:** The from-scratch implementation reveals the elegant mathematics of backpropagation. Notice the beautiful simplification in `dZ2 = A2 - y_true` for sigmoid + BCE loss—this is why this combination is so popular. The gradient flow analysis visually demonstrates the **vanishing gradient problem** that plagued deep learning for decades: with sigmoid/tanh activations, gradient norms drop by orders of magnitude in early layers, making them essentially untrainable. ReLU's constant gradient (0 or 1) solves this, which is why it became the default. When your deep network won't train, checking gradient norms per layer is the first diagnostic step.

---
