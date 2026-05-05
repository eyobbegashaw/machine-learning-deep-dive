Modern deep learning frameworks handle automatic differentiation, GPU acceleration, and provide high-level abstractions. PyTorch has become the dominant framework for research, while TensorFlow/Keras maintains strength in production deployment. A senior developer is fluent in at least one and understands the ecosystem.

#### Detailed Notes (70%)

- **PyTorch: Pythonic, Dynamic Computation Graphs**
  - **Core Philosophy:** Define-by-run. The computation graph is built dynamically on the fly as operations are executed. This makes debugging natural—you can use standard Python debuggers and insert print statements anywhere.
  - **Key Components:**
    - **`torch.Tensor`:** The fundamental data structure. GPU-compatible multi-dimensional array with autograd support.
    - **`torch.nn.Module`:** Base class for all neural network components. Subclass it to define layers and the forward pass. `nn.Linear`, `nn.Conv2d`, `nn.LSTM` are all Modules.
    - **`torch.optim`:** Optimization algorithms: SGD, Adam, RMSprop. Each has its own hyperparameters and update rules.
    - **`torch.utils.data.DataLoader`:** Efficient batching, shuffling, multi-process data loading. The `Dataset` class encapsulates data access.
    - **`torch.nn.functional`:** Stateless functions (ReLU, softmax, conv2d) that don't have learnable parameters.
  - **Training Loop Pattern:** Forward pass → compute loss → zero gradients → backward pass → optimizer step. This explicit loop gives full control over the training process.

- **TensorFlow/Keras: Declarative, Production-Ready**
  - **Core Philosophy:** Keras provides a high-level, declarative API. In TF2, eager execution is default (like PyTorch), but `@tf.function` can compile to static graphs for production speed.
  - **Key Components:**
    - **`tf.keras.Model`:** The base class. `Sequential` for simple feedforward networks; Functional API for complex architectures (multi-input, multi-output, skip connections).
    - **`model.compile()`:** Declares optimizer, loss, and metrics.
    - **`model.fit()`:** The built-in training loop with callbacks for early stopping, checkpointing, and learning rate scheduling.
  - **Ecosystem Advantages:**
    - **TensorFlow Serving:** Production model serving with gRPC/REST APIs.
    - **TensorFlow Lite:** Mobile and edge deployment.
    - **TensorFlow.js:** Browser-based inference.
    - **TFX (TensorFlow Extended):** Full ML pipeline orchestration.

- **Key Engineering Patterns:**
  - **`nn.Module` as Building Blocks:** Encapsulate reusable components. A `ResidualBlock`, an `AttentionHead`, a `TransformerEncoder`—each is a Module. This enables clean, composable architectures.
  - **Device Management:** Explicitly move tensors and models to devices: `model.to('cuda')`, `tensor.to('mps')` (Apple Silicon). Use `torch.device` for device-agnostic code.
  - **Mixed Precision Training:** Use `torch.cuda.amp.GradScaler` to train with float16 where safe, doubling throughput on modern GPUs.
  - **Distributed Training:** `torch.nn.DataParallel` (single machine, multi-GPU) or `torch.distributed` (multi-machine) for scaling to massive models.
  - **Gradient Accumulation:** Simulate larger batch sizes by accumulating gradients over multiple forward/backward passes before stepping the optimizer. Essential when GPU memory is limited.

#### Code Example: PyTorch Production Training Pipeline (30%)

We'll build a complete, production-quality training pipeline in PyTorch—the kind of code you'd actually deploy, not just a notebook snippet. It includes model definition, data loading, training with validation, checkpointing, and TensorBoard logging.

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, random_split
from torch.utils.tensorboard import SummaryWriter
import numpy as np
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import copy
from pathlib import Path
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

# Set device
device = torch.device('cuda' if torch.cuda.is_available() else 
                      'mps' if torch.backends.mps.is_available() else 
                      'cpu')
print(f"Using device: {device}")

# ===========================
# 1. CUSTOM DATASET CLASS
# ===========================
class TabularDataset(Dataset):
    """Encapsulates data loading in a reusable, efficient way."""
    
    def __init__(self, X, y, transform=None):
        self.X = torch.FloatTensor(X)
        self.y = torch.FloatTensor(y) if y.ndim == 1 else torch.FloatTensor(y)
        self.transform = transform
    
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        x = self.X[idx]
        y = self.y[idx]
        if self.transform:
            x = self.transform(x)
        return x, y

# ===========================
# 2. MODEL ARCHITECTURE (nn.Module)
# ===========================
class MLPClassifier(nn.Module):
    """
    Production-quality MLP with:
    - Configurable architecture via constructor
    - Batch normalization for training stability
    - Dropout for regularization
    - Proper weight initialization
    """
    def __init__(self, input_dim, hidden_dims, output_dim=1, 
                 dropout_rate=0.3, use_batch_norm=True):
        super().__init__()
        
        layers = []
        prev_dim = input_dim
        
        for i, hidden_dim in enumerate(hidden_dims):
            # Linear layer
            layers.append(nn.Linear(prev_dim, hidden_dim))
            
            # Batch normalization (before activation)
            if use_batch_norm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            
            # Activation
            layers.append(nn.ReLU(inplace=True))
            
            # Dropout (after activation)
            if dropout_rate > 0:
                layers.append(nn.Dropout(dropout_rate))
            
            prev_dim = hidden_dim
        
        # Output layer
        layers.append(nn.Linear(prev_dim, output_dim))
        
        self.network = nn.Sequential(*layers)
        self._init_weights()
    
    def _init_weights(self):
        """Kaiming initialization for ReLU layers."""
        for module in self.modules():
            if isinstance(module, nn.Linear):
                nn.init.kaiming_normal_(module.weight, mode='fan_in', nonlinearity='relu')
                if module.bias is not None:
                    nn.init.constant_(module.bias, 0)
    
    def forward(self, x):
        return self.network(x)

# ===========================
# 3. TRAINING ENGINE (OOP Design)
# ===========================
class TrainingEngine:
    """
    Encapsulates the training loop with:
    - Early stopping
    - Model checkpointing (best model)
    - Learning rate scheduling
    - TensorBoard logging
    - Gradient clipping
    """
    def __init__(self, model, device, config):
        self.model = model.to(device)
        self.device = device
        self.config = config
        
        # Optimizer
        self.optimizer = optim.AdamW(
            model.parameters(),
            lr=config['learning_rate'],
            weight_decay=config['weight_decay']
        )
        
        # Scheduler (cosine annealing with warm restarts)
        self.scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=config['scheduler_T0'], T_mult=2
        )
        
        # Loss function
        self.criterion = nn.BCEWithLogitsLoss()  # Combines sigmoid + BCE
        
        # Tracking
        self.best_val_loss = float('inf')
        self.best_model_state = None
        self.patience_counter = 0
        self.train_losses = []
        self.val_losses = []
        
        # TensorBoard
        if config.get('log_dir'):
            self.writer = SummaryWriter(config['log_dir'])
        else:
            self.writer = None
    
    def train_epoch(self, train_loader):
        """Single training epoch."""
        self.model.train()
        total_loss = 0.0
        
        for batch_idx, (data, target) in enumerate(train_loader):
            data, target = data.to(self.device), target.to(self.device)
            
            # Forward
            output = self.model(data).squeeze()
            loss = self.criterion(output, target)
            
            # Backward
            self.optimizer.zero_grad()
            loss.backward()
            
            # Gradient clipping (prevents exploding gradients)
            if self.config.get('grad_clip'):
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 
                                               self.config['grad_clip'])
            
            self.optimizer.step()
            total_loss += loss.item()
        
        return total_loss / len(train_loader)
    
    @torch.no_grad()
    def validate(self, val_loader):
        """Validation loop."""
        self.model.eval()
        total_loss = 0.0
        all_preds = []
        all_targets = []
        
        for data, target in val_loader:
            data, target = data.to(self.device), target.to(self.device)
            
            output = self.model(data).squeeze()
            loss = self.criterion(output, target)
            total_loss += loss.item()
            
            # Store predictions for metrics
            probs = torch.sigmoid(output)
            all_preds.append(probs.cpu().numpy())
            all_targets.append(target.cpu().numpy())
        
        avg_loss = total_loss / len(val_loader)
        all_preds = np.concatenate(all_preds)
        all_targets = np.concatenate(all_targets)
        
        # Calculate additional metrics
        pred_labels = (all_preds > 0.5).astype(float)
        accuracy = np.mean(pred_labels == all_targets)
        
        return avg_loss, accuracy, all_preds, all_targets
    
    def train(self, train_loader, val_loader, n_epochs):
        """Full training loop with early stopping and checkpointing."""
        
        for epoch in range(n_epochs):
            # Train
            train_loss = self.train_epoch(train_loader)
            self.train_losses.append(train_loss)
            
            # Validate
            val_loss, val_acc, _, _ = self.validate(val_loader)
            self.val_losses.append(val_loss)
            
            # Learning rate scheduling
            self.scheduler.step()
            current_lr = self.scheduler.get_last_lr()[0]
            
            # Logging
            if self.writer:
                self.writer.add_scalar('Loss/train', train_loss, epoch)
                self.writer.add_scalar('Loss/val', val_loss, epoch)
                self.writer.add_scalar('Accuracy/val', val_acc, epoch)
                self.writer.add_scalar('LR', current_lr, epoch)
            
            # Checkpoint best model
            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.best_model_state = copy.deepcopy(self.model.state_dict())
                self.patience_counter = 0
                improved = True
            else:
                self.patience_counter += 1
                improved = False
            
            # Early stopping
            if self.patience_counter >= self.config['early_stopping_patience']:
                print(f"\nEarly stopping triggered at epoch {epoch + 1}")
                break
            
            # Progress reporting
            if epoch % self.config['log_interval'] == 0:
                status = "✓" if improved else f"(patience: {self.patience_counter})"
                print(f"Epoch {epoch:3d}/{n_epochs} | Train Loss: {train_loss:.4f} | "
                      f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | "
                      f"LR: {current_lr:.6f} {status}")
        
        # Restore best model
        self.model.load_state_dict(self.best_model_state)
        
        if self.writer:
            self.writer.close()
        
        return self.train_losses, self.val_losses
    
    def save_model(self, path):
        """Save model with metadata."""
        checkpoint = {
            'model_state_dict': self.best_model_state,
            'config': self.config,
            'best_val_loss': self.best_val_loss,
            'train_losses': self.train_losses,
            'val_losses': self.val_losses,
        }
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        torch.save(checkpoint, path)
        print(f"Model saved to {path}")

# ===========================
# 4. EXPERIMENT: FULL TRAINING PIPELINE
# ===========================
print("\n" + "=" * 60)
print("PYTORCH PRODUCTION TRAINING PIPELINE")
print("=" * 60)

# Generate data
X, y = make_classification(n_samples=5000, n_features=30, n_informative=15,
                           n_redundant=5, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, 
                                                     random_state=42, stratify=y)

# Create datasets
train_dataset = TabularDataset(X_train, y_train)
test_dataset = TabularDataset(X_test, y_test)

# Split train into train/val
val_size = int(0.15 * len(train_dataset))
train_size = len(train_dataset) - val_size
train_subset, val_subset = random_split(train_dataset, [train_size, val_size], 
                                         generator=torch.Generator().manual_seed(42))

# DataLoaders
train_loader = DataLoader(train_subset, batch_size=64, shuffle=True, num_workers=0)
val_loader = DataLoader(val_subset, batch_size=128, shuffle=False, num_workers=0)
test_loader = DataLoader(test_dataset, batch_size=128, shuffle=False, num_workers=0)

# Model configuration
config = {
    'input_dim': 30,
    'hidden_dims': [128, 64, 32],
    'output_dim': 1,
    'dropout_rate': 0.3,
    'use_batch_norm': True,
    
    # Training config
    'learning_rate': 0.001,
    'weight_decay': 1e-4,
    'scheduler_T0': 20,
    'grad_clip': 1.0,
    'early_stopping_patience': 15,
    'log_interval': 10,
    'log_dir': f'runs/experiment_{datetime.now().strftime("%Y%m%d_%H%M%S")}',
}

# Create model
model = MLPClassifier(
    input_dim=config['input_dim'],
    hidden_dims=config['hidden_dims'],
    output_dim=config['output_dim'],
    dropout_rate=config['dropout_rate'],
    use_batch_norm=config['use_batch_norm']
)

print(f"\nModel Architecture:\n{model}")
print(f"\nTotal Parameters: {sum(p.numel() for p in model.parameters()):,}")

# Train
engine = TrainingEngine(model, device, config)
train_losses, val_losses = engine.train(train_loader, val_loader, n_epochs=100)

# Final evaluation
engine.model.eval()
val_loss, val_acc, val_probs, val_targets = engine.validate(val_loader)
test_loss, test_acc, test_probs, test_targets = engine.validate(test_loader)

print(f"\n{'=' * 60}")
print(f"FINAL RESULTS")
print(f"{'=' * 60}")
print(f"Validation - Loss: {val_loss:.4f}, Accuracy: {val_acc:.4f}")
print(f"Test       - Loss: {test_loss:.4f}, Accuracy: {test_acc:.4f}")

# Save model
engine.save_model('models/best_model.pt')

# ===========================
# 5. TRAINING VISUALIZATION
# ===========================
fig, axes = plt.subplots(1, 2, figsize=(15, 5))

axes[0].plot(train_losses, lw=2, label='Training Loss')
axes[0].plot(val_losses, lw=2, label='Validation Loss')
axes[0].axvspan(len(train_losses) - config['early_stopping_patience'], len(train_losses),
                alpha=0.1, color='red', label='Patience Window')
axes[0].set_xlabel('Epoch')
axes[0].set_ylabel('Loss')
axes[0].set_title('Training and Validation Loss', fontweight='bold')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# Prediction distribution
axes[1].hist(val_probs[val_targets == 0], bins=30, alpha=0.5, label='Class 0 (Val)', density=True)
axes[1].hist(val_probs[val_targets == 1], bins=30, alpha=0.5, label='Class 1 (Val)', density=True)
axes[1].axvline(x=0.5, color='red', linestyle='--', alpha=0.5, label='Decision Boundary')
axes[1].set_xlabel('Predicted Probability')
axes[1].set_ylabel('Density')
axes[1].set_title('Model Prediction Distribution', fontweight='bold')
axes[1].legend()

plt.suptitle('Production-Grade Neural Network Training', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 6. MODEL LOADING AND INFERENCE
# ===========================
print("\n--- Model Loading Example ---")
# Load saved model
checkpoint = torch.load('models/best_model.pt', map_location=device)
loaded_model = MLPClassifier(
    input_dim=config['input_dim'],
    hidden_dims=config['hidden_dims'],
    output_dim=config['output_dim'],
    dropout_rate=config['dropout_rate'],
    use_batch_norm=config['use_batch_norm']
)
loaded_model.load_state_dict(checkpoint['model_state_dict'])
loaded_model.to(device)
loaded_model.eval()

# Batch inference
with torch.no_grad():
    sample_batch, _ = next(iter(test_loader))
    predictions = torch.sigmoid(loaded_model(sample_batch.to(device)))
    print(f"Sample predictions shape: {predictions.shape}")
    print(f"First 10 predictions: {predictions[:10].squeeze().cpu().numpy().round(4)}")
```

**Senior Developer Insight:** This `TrainingEngine` class embodies production best practices I've refined over years: `BCEWithLogitsLoss` combines sigmoid + BCE in a numerically stable way, gradient clipping prevents a single bad batch from wrecking training, cosine annealing with warm restarts often outperforms step decay, and the checkpoint-restore pattern ensures you always keep the best model regardless of final epoch performance. The separation of concerns—`TabularDataset` for data, `MLPClassifier` for architecture, `TrainingEngine` for training logic—makes this codebase extensible and testable. When I inherit a notebook full of training loops with no structure, refactoring to this pattern is my first task.

---

 