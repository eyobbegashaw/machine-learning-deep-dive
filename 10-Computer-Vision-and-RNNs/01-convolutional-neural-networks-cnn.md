CNNs revolutionized computer vision by baking the inductive bias of translation invariance directly into the architecture. Instead of learning to recognize a cat in every position independently, a CNN learns a cat-detecting filter that sweeps across the entire image.

#### Detailed Notes (70%)

- **The Core Operations: Convolution and Pooling**
  - **Convolution:** A filter (kernel) slides across the input, computing dot products at each position. The same filter is applied everywhere—this is **weight sharing**, which dramatically reduces parameters and enforces translation invariance. A 3×3 filter has only 9 weights regardless of input size.
  - **Feature Maps:** The output of applying one filter. Early layers learn low-level features (edges, corners, textures); middle layers learn parts (eyes, wheels); deep layers learn whole objects (faces, cars).
  - **Pooling:** Downsampling that reduces spatial dimensions. Max pooling (take maximum in a window) introduces local translation invariance. Average pooling is smoother. Global average pooling collapses each feature map to a single number—commonly used before the classifier in modern architectures.
  - **Multiple Channels:** RGB images have 3 input channels. A convolutional layer can have many output channels (e.g., 64, 128), each learning a different filter. A 3×3×3×64 convolution has 3×3×3×64 = 1,728 parameters.

- **Architectural Principles (The Design Rules):**
  - **Receptive Field:** The region of the input that influences a neuron. Deeper layers have larger receptive fields (they "see" more of the image). Stacking many 3×3 convolutions gives the same receptive field as one large filter but with fewer parameters and more non-linearities.
  - **The VGG Pattern:** Stack 2-3 convolutions with the same number of channels, then pool. Repeat, doubling channels each time. This systematic design inspired most later architectures.
  - **Skip Connections (ResNet's Innovation):** `output = F(x) + x`. The identity shortcut allows gradients to flow directly backward, enabling training of networks with 100+ layers. Without skip connections, very deep networks perform worse than shallower ones—the degradation problem.
  - **1×1 Convolutions:** Used for channel-wise dimensionality reduction/expansion with minimal computation. Essential building block of Inception and modern efficient architectures.

- **The Evolution of CNN Architectures (A Brief History):**
  - **LeNet-5 (1998):** The original CNN for digit recognition. Conv → Pool → Conv → Pool → FC → FC.
  - **AlexNet (2012):** Deep CNN that won ImageNet by a huge margin. Introduced ReLU, dropout, and GPU training.
  - **VGG (2014):** Deeper with only 3×3 filters. Simple, elegant, but parameter-heavy (138M params).
  - **ResNet (2015):** Skip connections enable 152+ layers. Still a strong baseline for many tasks.
  - **EfficientNet (2019):** Neural architecture search to find optimal depth, width, and resolution scaling. State-of-the-art for resource-constrained deployments.
  - **Vision Transformers (ViT, 2020+):** Apply transformer architectures to image patches. Challenging CNN dominance, especially for large-scale pretraining.

- **Practical CNN Engineering:**
  - **Batch Normalization:** Normalizes activations within a mini-batch. Placed after convolution, before activation. Enables higher learning rates, reduces initialization sensitivity, and acts as a regularizer.
  - **Data Augmentation:** Essential for vision tasks. Random crops, flips, rotations, color jitter, MixUp, CutMix. Effectively increases dataset size and teaches invariance.
  - **Transfer Learning:** For most practical applications, don't train from scratch. Use a model pretrained on ImageNet, replace the classifier head, and fine-tune. This works even for non-photographic domains (medical, satellite) with enough fine-tuning layers.
  - **Receptive Field Calculation:** For debugging—know exactly what input region influences each output. Formula: `RF_out = RF_in + (kernel_size - 1) × stride_accumulated`.

#### Code Example: CNN from Scratch to Transfer Learning (30%)

```python
import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms, models
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix
import seaborn as sns
from tqdm import tqdm
import warnings
warnings.filterwarnings('ignore')

device = torch.device('cuda' if torch.cuda.is_available() else 
                      'mps' if torch.backends.mps.is_available() else 'cpu')
print(f"Device: {device}")

# ===========================
# 1. CONVOLUTION VISUALIZATION
# ===========================
# Demonstrate what convolutions actually compute
def visualize_convolution():
    """Show how a convolution filter transforms an image."""
    # Create a simple 8x8 "image" with a vertical edge
    image = np.zeros((8, 8))
    image[:, :4] = 1.0  # Left half white, right half black
    
    # Edge detection filters
    filters = {
        'Vertical Edge': np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]]),
        'Horizontal Edge': np.array([[-1, -1, -1], [0, 0, 0], [1, 1, 1]]),
        'Blur (Mean)': np.ones((3, 3)) / 9,
        'Sharpen': np.array([[0, -1, 0], [-1, 5, -1], [0, -1, 0]]),
    }
    
    fig, axes = plt.subplots(1, 5, figsize=(15, 4))
    axes[0].imshow(image, cmap='gray')
    axes[0].set_title('Original Image\n(8×8)', fontweight='bold')
    axes[0].axis('off')
    
    for idx, (name, kernel) in enumerate(filters.items(), 1):
        # Manual convolution (using correlation, which is convolution without kernel flip)
        output = np.zeros((6, 6))
        for i in range(6):
            for j in range(6):
                output[i, j] = np.sum(image[i:i+3, j:j+3] * kernel)
        
        axes[idx].imshow(output, cmap='gray')
        axes[idx].set_title(f'{name}\nKernel:\n{kernel}', fontsize=9, fontweight='bold')
        axes[idx].axis('off')
    
    plt.suptitle('What Convolution Filters Do', fontsize=14, fontweight='bold')
    plt.tight_layout()
    plt.show()

visualize_convolution()

# ===========================
# 2. CUSTOM CNN ARCHITECTURE
# ===========================
class ConvBlock(nn.Module):
    """Reusable convolutional block: Conv → BN → ReLU → MaxPool."""
    def __init__(self, in_channels, out_channels, kernel_size=3, pool=True):
        super().__init__()
        padding = kernel_size // 2
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, 
                              padding=padding, bias=False)
        self.bn = nn.BatchNorm2d(out_channels)
        self.pool = nn.MaxPool2d(2) if pool else nn.Identity()
    
    def forward(self, x):
        x = self.conv(x)
        x = self.bn(x)
        x = F.relu(x, inplace=True)
        x = self.pool(x)
        return x

class CustomCNN(nn.Module):
    """
    VGG-style CNN with systematic channel doubling.
    Architecture: Input(3,32,32) → Conv(32) → Conv(64) → Conv(128) → Conv(256) → GAP → FC
    """
    def __init__(self, input_channels=3, num_classes=10):
        super().__init__()
        
        # Feature extractor: sequential conv blocks
        self.features = nn.Sequential(
            ConvBlock(input_channels, 32, pool=True),    # 32×16×16
            ConvBlock(32, 64, pool=True),                 # 64×8×8
            ConvBlock(64, 128, pool=True),                # 128×4×4
            ConvBlock(128, 256, pool=True),               # 256×2×2
        )
        
        # Global Average Pooling (instead of Flatten + FC)
        self.gap = nn.AdaptiveAvgPool2d(1)  # Output: (batch, 256, 1, 1)
        
        # Classifier head
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.5),
            nn.Linear(128, num_classes)
        )
    
    def forward(self, x):
        x = self.features(x)
        x = self.gap(x)
        x = self.classifier(x)
        return x
    
    def get_feature_maps(self, x, layer_name=None):
        """Extract intermediate feature maps for visualization."""
        feature_maps = {}
        for name, module in self.features.named_children():
            x = module(x)
            feature_maps[name] = x.detach()
        return feature_maps

# ===========================
# 3. RESIDUAL BLOCK (RESNET STYLE)
# ===========================
class ResidualBlock(nn.Module):
    """
    Classic ResNet block with skip connection.
    Architecture: x → Conv → BN → ReLU → Conv → BN → + → ReLU
                                                |________↑ (skip)
    """
    def __init__(self, channels, reduction=False):
        super().__init__()
        stride = 2 if reduction else 1
        
        self.conv1 = nn.Conv2d(channels, channels, 3, stride=stride, 
                               padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(channels)
        self.conv2 = nn.Conv2d(channels, channels, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        
        # If stride > 1, need to downsample skip connection too
        self.skip = nn.Identity() if stride == 1 else \
                    nn.Conv2d(channels, channels, 1, stride=stride, bias=False)
    
    def forward(self, x):
        identity = self.skip(x)
        
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.relu(out, inplace=True)
        out = self.conv2(out)
        out = self.bn2(out)
        
        out += identity  # Skip connection
        out = F.relu(out, inplace=True)
        return out

# ===========================
# 4. TRAINING PIPELINE
# ===========================
# Load CIFAR-10 dataset
transform_train = transforms.Compose([
    transforms.RandomCrop(32, padding=4),
    transforms.RandomHorizontalFlip(),
    transforms.ColorJitter(brightness=0.2, contrast=0.2),
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

transform_test = transforms.Compose([
    transforms.ToTensor(),
    transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2470, 0.2435, 0.2616))
])

full_train = datasets.CIFAR10(root='./data', train=True, download=True, transform=transform_train)
test_set = datasets.CIFAR10(root='./data', train=False, download=True, transform=transform_test)

# Use subset for faster demo (remove for full training)
train_set = Subset(full_train, range(10000))
val_set = Subset(full_train, range(45000, 50000))

train_loader = DataLoader(train_set, batch_size=128, shuffle=True, num_workers=2)
val_loader = DataLoader(val_set, batch_size=128, shuffle=False, num_workers=2)
test_loader = DataLoader(test_set, batch_size=128, shuffle=False, num_workers=2)

# Training function
def train_epoch(model, loader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    correct = 0
    total = 0
    for data, target in tqdm(loader, desc='Training', leave=False):
        data, target = data.to(device), target.to(device)
        optimizer.zero_grad()
        output = model(data)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
        _, pred = output.max(1)
        total += target.size(0)
        correct += pred.eq(target).sum().item()
    return total_loss / len(loader), correct / total

@torch.no_grad()
def evaluate(model, loader, criterion, device):
    model.eval()
    total_loss = 0
    correct = 0
    total = 0
    all_preds = []
    all_targets = []
    for data, target in loader:
        data, target = data.to(device), target.to(device)
        output = model(data)
        loss = criterion(output, target)
        total_loss += loss.item()
        _, pred = output.max(1)
        total += target.size(0)
        correct += pred.eq(target).sum().item()
        all_preds.extend(pred.cpu().numpy())
        all_targets.extend(target.cpu().numpy())
    return total_loss / len(loader), correct / total, all_preds, all_targets

# ===========================
# 5. TRAIN AND COMPARE
# ===========================
print("\n" + "=" * 60)
print("TRAINING CUSTOM CNN ON CIFAR-10")
print("=" * 60)

model = CustomCNN(input_channels=3, num_classes=10).to(device)
print(f"Custom CNN parameters: {sum(p.numel() for p in model.parameters()):,}")
print(f"Model structure:\n{model}\n")

optimizer = optim.AdamW(model.parameters(), lr=0.001, weight_decay=1e-4)
scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=20)
criterion = nn.CrossEntropyLoss()

train_losses, val_losses = [], []
train_accs, val_accs = [], []

for epoch in range(15):
    train_loss, train_acc = train_epoch(model, train_loader, optimizer, criterion, device)
    val_loss, val_acc, _, _ = evaluate(model, val_loader, criterion, device)
    scheduler.step()
    
    train_losses.append(train_loss)
    val_losses.append(val_loss)
    train_accs.append(train_acc)
    val_accs.append(val_acc)
    
    print(f"Epoch {epoch+1:2d}: Train Loss={train_loss:.4f}, Train Acc={train_acc:.4f} | "
          f"Val Loss={val_loss:.4f}, Val Acc={val_acc:.4f}")

# Final test evaluation
test_loss, test_acc, test_preds, test_targets = evaluate(model, test_loader, criterion, device)
print(f"\nFinal Test Accuracy: {test_acc:.4f}")

# ===========================
# 6. VISUALIZATION DASHBOARD
# ===========================
class_names = ['airplane', 'automobile', 'bird', 'cat', 'deer', 
               'dog', 'frog', 'horse', 'ship', 'truck']

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

# Plot 1: Training curves
ax = axes[0, 0]
ax.plot(train_losses, 'b-', lw=2, label='Train Loss')
ax.plot(val_losses, 'r-', lw=2, label='Val Loss')
ax.set_xlabel('Epoch'); ax.set_ylabel('Loss')
ax.set_title('Loss Curves', fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3)

ax = axes[0, 1]
ax.plot(train_accs, 'b-', lw=2, label='Train Acc')
ax.plot(val_accs, 'r-', lw=2, label='Val Acc')
ax.set_xlabel('Epoch'); ax.set_ylabel('Accuracy')
ax.set_title('Accuracy Curves', fontweight='bold')
ax.legend(); ax.grid(True, alpha=0.3)

# Plot 2: Confusion Matrix
ax = axes[0, 2]
cm = confusion_matrix(test_targets, test_preds)
cm_norm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
sns.heatmap(cm_norm, annot=True, fmt='.2f', cmap='Blues', ax=ax,
            xticklabels=class_names, yticklabels=class_names)
ax.set_title('Normalized Confusion Matrix', fontweight='bold')
ax.set_xlabel('Predicted'); ax.set_ylabel('True')
plt.setp(ax.get_xticklabels(), rotation=45, ha='right')
plt.setp(ax.get_yticklabels(), rotation=0)

# Plot 3: Feature Map Visualization (first conv layer)
ax1 = axes[1, 0]
sample_img, _ = next(iter(test_loader))
sample_img = sample_img[0:1].to(device)
model.eval()
with torch.no_grad():
    feature_maps = model.get_feature_maps(sample_img)

first_maps = feature_maps['0'][0, :8].cpu().numpy()  # First 8 feature maps
# Create a grid of the feature maps
grid = np.zeros((8 * 4, 8 * 4))  # Assuming 16x16 feature maps (after first pool)
for i in range(8):
    row, col = i // 4, i % 4
    # Resize to match (use simple visualization size)
    fm = first_maps[i]
    fm_norm = (fm - fm.min()) / (fm.max() - fm.min() + 1e-8)
    ax1.imshow(fm_norm, cmap='viridis', extent=[col*4, (col+1)*4, (3-row)*4, (4-row)*4])
ax1.set_xlim(0, 16)
ax1.set_ylim(0, 16)
ax1.set_title('First Layer Feature Maps\n(What early filters detect)', fontweight='bold')
ax1.axis('off')

# Plot 4: Per-Class Accuracy
ax = axes[1, 1]
per_class_acc = cm.diagonal() / cm.sum(axis=1)
colors = ['green' if acc > 0.7 else 'orange' if acc > 0.5 else 'red' for acc in per_class_acc]
ax.barh(class_names, per_class_acc, color=colors, alpha=0.8)
ax.axvline(x=0.7, color='blue', linestyle='--', alpha=0.5, label='70%')
ax.set_xlabel('Accuracy')
ax.set_title('Per-Class Accuracy', fontweight='bold')
ax.set_xlim(0, 1)
ax.legend()

# Plot 5: Filter Visualization
ax = axes[1, 2]
# Extract first conv layer weights
first_conv_weights = model.features[0].conv.weight.data.cpu().numpy()
# Show first 16 filters
for i in range(16):
    row, col = i // 4, i % 4
    filter_weights = first_conv_weights[i, 0]  # First input channel
    filter_norm = (filter_weights - filter_weights.min()) / (filter_weights.max() - filter_weights.min() + 1e-8)
    ax.imshow(filter_norm, cmap='RdBu_r', extent=[col*4, (col+1)*4, (3-row)*4, (4-row)*4])
ax.set_xlim(0, 16)
ax.set_ylim(0, 16)
ax.set_title('Learned Filters (3×3 kernels)\nRed=Positive, Blue=Negative', fontweight='bold')
ax.axis('off')

plt.suptitle(f'CNN Analysis Dashboard (Test Accuracy: {test_acc:.3f})', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 7. RECEPTIVE FIELD CALCULATION
# ===========================
print("\n--- Receptive Field Analysis ---")
def compute_receptive_field(layers):
    """Calculate receptive field for a series of conv/pool layers."""
    rf = 1
    stride = 1
    for name, kernel_size, layer_stride in layers:
        rf = rf + (kernel_size - 1) * stride
        stride *= layer_stride
        print(f"  After {name}: RF = {rf}, Stride = {stride}")
    return rf

print("Custom CNN Receptive Field:")
layers = [
    ("Conv3->Pool2", 3, 2),
    ("Conv3->Pool2", 3, 2),
    ("Conv3->Pool2", 3, 2),
    ("Conv3->Pool2", 3, 2),
]
rf = compute_receptive_field(layers)
print(f"Final receptive field: {rf}×{rf} pixels")
print(f"Input image: 32×32 → Each output neuron sees {rf}×{rf} region")
```

**Senior Developer Insight:** The convolution visualization demystifies what filters actually compute—edge detection, blurring, sharpening are all just specific kernel weight patterns. The `ResidualBlock` implementation shows how ResNet's key insight (skip connections) is just a few lines of code with profound implications. The feature map visualization reveals that early-layer filters learn edge detectors (as shown by the high-contrast patterns), confirming the model is learning meaningful features. The receptive field calculation is a practical debugging tool: if your model can't recognize large objects, check if the receptive field covers the object size. For transfer learning in production, I almost always start with a pretrained ResNet-50 or EfficientNet—the custom CNN here is for understanding, but pretrained models typically outperform from-scratch training by 5-15% accuracy on small to medium datasets.

---
