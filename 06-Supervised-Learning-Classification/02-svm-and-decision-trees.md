SVM and Decision Trees represent another philosophical divide: SVM constructs an optimal mathematical boundary with strong theoretical guarantees, while Decision Trees build an interpretable rule-based structure that mimics human reasoning.

#### Detailed Notes (70%)

- **Support Vector Machines (SVM): The Maximum Margin Classifier**
  - **Core Concept:** Find the hyperplane that maximizes the *margin*—the minimum distance between the decision boundary and any training instance. The instances on the edge of the margin are the **support vectors**; only they define the boundary.
  - **The Kernel Trick:** For non-linear data, SVM projects features into a higher-dimensional space where the classes become linearly separable, but does so *implicitly* using a kernel function `K(x, x') = φ(x)·φ(x')`. This avoids the computational cost of explicitly computing `φ(x)`.
    - **Linear Kernel:** `K(x, x') = x·x'`. No transformation. Good for high-dimensional data (text).
    - **RBF (Gaussian) Kernel:** `K(x, x') = exp(-γ||x - x'||²)`. The most common non-linear kernel. Creates smooth boundaries.
    - **Polynomial Kernel:** `K(x, x') = (γx·x' + r)^d`. Can be unstable; RBF is typically preferred.
  - **Hyperparameters:**
    - **C (Regularization):** Controls the trade-off between wide margin and misclassification. Low C = wide margin, more tolerance for errors (high bias). High C = narrow margin, fewer errors allowed (high variance, potential overfitting).
    - **γ (gamma, for RBF):** Controls the influence radius of a single training example. Low γ = large radius, smoother boundary. High γ = small radius, complex wiggly boundary (overfitting risk).

- **Decision Trees: The Interpretable Rule Engine**
  - **Core Concept:** Recursively partition the feature space by asking yes/no questions. Each node is a feature-threshold test, each leaf is a class prediction.
  - **Splitting Criteria:**
    - **Gini Impurity:** `G = 1 - Σ p_k²`. Measures how mixed the classes are in a node. Favors larger partitions.
    - **Entropy:** `H = -Σ p_k log₂(p_k)`. Measures disorder. Tends to produce more balanced trees than Gini.
  - **Why Trees Alone Are Fragile (The Overfitting Problem):** A fully-grown tree can fit any training set perfectly (zero training error) by creating one leaf per instance. This is pure overfitting. This is why we never use a single Decision Tree in production—we use ensembles (Random Forest, GBM) that combine hundreds or thousands of trees.
  - **Feature Importance:** Trees naturally provide `feature_importances_` based on how much each feature reduces impurity, averaged across all splits. This is one of the most-used interpretability tools in industry.

#### Code Example: SVM Kernel Comparison and Tree Pruning (30%)

We'll build a visual exploration of SVM kernels and demonstrate how decision tree depth controls the bias-variance tradeoff, with a focus on feature importance extraction.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.datasets import make_classification, make_moons
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.preprocessing import StandardScaler
import pandas as pd

# --- 1. SVM Kernel Comparison on Non-Linear Data ---
X, y = make_moons(n_samples=200, noise=0.25, random_state=42)
X = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Test different kernels and C/gamma values
svm_configs = [
    ('Linear', 'linear', {'C': 1.0}, {}),
    ('RBF (C=1, γ=1)', 'rbf', {'C': 1.0, 'gamma': 1.0}, {}),
    ('RBF (C=10, γ=1)', 'rbf', {'C': 10.0, 'gamma': 1.0}, {}),
    ('RBF (C=1, γ=0.2)', 'rbf', {'C': 1.0, 'gamma': 0.2}, {}),
    ('RBF (C=1, γ=5)', 'rbf', {'C': 1.0, 'gamma': 5.0}, {}),
    ('Poly (degree=3)', 'poly', {'C': 1.0, 'degree': 3}, {})
]

fig, axes = plt.subplots(2, 3, figsize=(18, 11))

def plot_svm_boundary(ax, model, X, y, title):
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.3, X[:, 0].max() + 0.3
    y_min, y_max = X[:, 1].min() - 0.3, X[:, 1].max() + 0.3
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu')
    ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='k', s=40)
    
    # Highlight support vectors
    if hasattr(model, 'support_vectors_'):
        ax.scatter(model.support_vectors_[:, 0], model.support_vectors_[:, 1],
                  s=100, facecolors='none', edgecolors='lime', linewidths=2,
                  label=f'SVs: {len(model.support_vectors_)}')
        ax.legend(fontsize=7, loc='upper left')
    
    ax.set_title(title, fontsize=10, fontweight='bold')

for ax, (name, kernel, params, extra) in zip(axes.ravel(), svm_configs):
    model = SVC(kernel=kernel, **params, **extra)
    model.fit(X_train, y_train)
    test_acc = model.score(X_test, y_test)
    plot_svm_boundary(ax, model, X, y, f'{name}\nTest Acc: {test_acc:.3f}')

plt.suptitle('SVM Kernels: How C and γ Shape Decision Boundaries', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- 2. Decision Tree: Depth, Pruning, and Feature Importance ---
print("=" * 60)
print("DECISION TREE: DEPTH, PRUNING & FEATURE IMPORTANCE")
print("=" * 60)

# Generate data with 10 features, only 5 informative
X, y = make_classification(n_samples=500, n_features=10, n_informative=5, 
                           n_redundant=2, random_state=42)
feature_names = [f'Feature_{i}' for i in range(10)]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, random_state=42)

# Compare different max_depth values
depths = [None, 6, 4, 3, 2, 1]
fig, axes = plt.subplots(2, 3, figsize=(16, 10))

for ax, depth in zip(axes.ravel(), depths):
    tree = DecisionTreeClassifier(
        max_depth=depth, 
        min_samples_split=10,
        min_samples_leaf=5,
        random_state=42
    )
    
    # Cross-validated scores for bias-variance analysis
    train_scores = cross_val_score(tree, X_train, y_train, cv=5)
    tree.fit(X_train, y_train)
    test_acc = tree.score(X_test, y_test)
    
    depth_str = 'Unlimited' if depth is None else depth
    ax.barh(range(10), tree.feature_importances_, color='teal', alpha=0.7)
    ax.set_yticks(range(10))
    ax.set_yticklabels(feature_names)
    ax.set_xlabel('Importance')
    ax.set_title(f'Depth={depth_str}\nCV Mean={train_scores.mean():.3f}, Test={test_acc:.3f}')
    ax.axvline(x=0.1, color='red', linestyle='--', alpha=0.5, label='Threshold')
    if depth == depths[0]:
        ax.legend()

plt.suptitle('Decision Tree: Feature Importances at Different Depths', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- 3. Visualizing the Best Tree ---
best_tree = DecisionTreeClassifier(max_depth=3, min_samples_split=20, random_state=42)
best_tree.fit(X_train, y_train)

fig, ax = plt.subplots(figsize=(20, 10))
plot_tree(best_tree, 
          feature_names=feature_names,
          class_names=['Class 0', 'Class 1'],
          filled=True, 
          rounded=True,
          proportion=True,
          fontsize=10,
          ax=ax)
plt.title('Interpretable Decision Tree (Depth=3): Human-Readable Rules', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# Print actual decision rules
from sklearn.tree import export_text
tree_rules = export_text(best_tree, feature_names=feature_names)
print("\nDecision Rules:")
print(tree_rules)

# --- 4. Bias-Variance Analysis ---
print("\n--- Bias-Variance Tradeoff ---")
depths_to_test = [1, 2, 3, 4, 5, 6, 8, 10, 15, None]
results = []

for depth in depths_to_test:
    tree = DecisionTreeClassifier(max_depth=depth, random_state=42)
    train_score = tree.fit(X_train, y_train).score(X_train, y_train)
    test_score = tree.score(X_test, y_test)
    cv_scores = cross_val_score(tree, X_train, y_train, cv=5)
    
    results.append({
        'Max Depth': str(depth),
        'Train Acc': train_score,
        'CV Mean': cv_scores.mean(),
        'CV Std': cv_scores.std(),
        'Test Acc': test_score,
        'N Leaves': tree.get_n_leaves()
    })

results_df = pd.DataFrame(results)
print(results_df.to_string(index=False))
```

**Senior Developer Insight:** The SVM kernel visualization demonstrates that **γ controls the "wiggliness" of the boundary.** γ=5 creates an island around every data point (severe overfitting), while γ=0.2 creates a smooth, robust boundary. The number of support vectors is a direct measure of model complexity—fewer SVs means a simpler, more generalizable model. For Decision Trees, the feature importance plot reveals that overly complex trees (depth unlimited) spread importance across noise features, while simpler trees concentrate importance on the truly informative features. In a production system, I'd use a depth-3 tree for *explanation* to stakeholders (as shown in the `plot_tree` visualization), but a Random Forest or GBM for actual *prediction*, which we cover next.

---
