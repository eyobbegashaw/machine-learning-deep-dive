These two algorithms represent opposite philosophies: Logistic Regression is parametric, interpretable, and makes strong assumptions; KNN is non-parametric, lazy, and makes almost no assumptions. Understanding both provides a foundation for all classification work.

#### Detailed Notes (70%)

- **Logistic Regression: The Workhorse Classifier**
  - **Core Concept:** Despite the name, it's a classification, not regression, algorithm. It models the *probability* that an instance belongs to a particular class using the **sigmoid function**: `P(y=1|x) = 1 / (1 + e^(-z))` where `z = w·x + b`.
  - **Decision Boundary:** Despite the non-linear sigmoid output, the *decision boundary* is strictly linear. If `z = w·x + b = 0`, then `P(y=1) = 0.5`. This is a hyperplane in feature space.
  - **Loss Function: Log Loss (Cross-Entropy).** Unlike linear regression's MSE, logistic regression uses: `Loss = -[y log(ŷ) + (1-y) log(1-ŷ)]`. This loss heavily penalizes confident wrong predictions (ŷ≈1 when y=0), which MSE does not.
  - **Multi-class Extension:** Softmax regression (multinomial logistic regression) generalizes the sigmoid to K classes: `P(y=k|x) = e^(z_k) / Σ e^(z_j)`.
  - **Interpretability:** The coefficients represent *log-odds*. `exp(w₁)` gives the odds ratio: a one-unit increase in `x₁` multiplies the odds of the positive class by `exp(w₁)`. This is priceless for regulated industries (finance, healthcare).

- **K-Nearest Neighbors (KNN): The Lazy Learner**
  - **Core Concept:** No training at all (hence "lazy"). To classify a new point, find the K closest points in the training set and take a majority vote.
  - **Hyperparameters:**
    - **K (number of neighbors):** Small K (1, 3) creates complex, jagged boundaries (low bias, high variance). Large K smooths the boundary (high bias, low variance). Always use odd K for binary classification to avoid ties.
    - **Distance Metric:** Euclidean is default, but Manhattan, Minkowski, or cosine similarity might be better depending on the data. Feature scaling is **mandatory**—KNN is perhaps the most scaling-sensitive algorithm.
  - **Curse of Dimensionality:** KNN fails catastrophically in high dimensions. As dimensions increase, all points become roughly equidistant, rendering "nearest" meaningless. Never use KNN for wide datasets (>~20 features) without dimensionality reduction.
  - **Computational Cost:** Inference is `O(nd)`—it must scan the entire training set. For production, you need approximate nearest neighbor (ANN) libraries like `faiss` or `annoy`, not Scikit-learn's brute force.

#### Code Example: Decision Boundary Showdown with Probability Calibration (30%)

We'll visualize the fundamental difference between linear (Logistic Regression) and highly non-linear (KNN) decision boundaries, and critically examine probability calibration—an often-overlooked diagnostic.

```python
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.datasets import make_moons, make_circles
from sklearn.preprocessing import StandardScaler
from sklearn.calibration import calibration_curve
from sklearn.model_selection import train_test_split

# --- Generate Datasets ---
datasets = {
    'Linear Separable': make_moons(n_samples=300, noise=0.15, random_state=42),
    'Non-Linear (Moons)': make_moons(n_samples=300, noise=0.25, random_state=42),
    'Non-Linear (Circles)': make_circles(n_samples=300, noise=0.15, factor=0.5, random_state=42)
}

# --- Plot Decision Boundaries ---
fig, axes = plt.subplots(3, 3, figsize=(18, 16))

def plot_decision_boundary(ax, model, X, y, title):
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)
    
    ax.contourf(xx, yy, Z, alpha=0.3, cmap='RdYlBu', levels=[-0.5, 0.5, 1.5])
    scatter = ax.scatter(X[:, 0], X[:, 1], c=y, cmap='RdYlBu', edgecolors='k', s=50)
    ax.set_title(title, fontsize=12, fontweight='bold')
    ax.set_xlabel('Feature 1')
    ax.set_ylabel('Feature 2')

models = {
    'Logistic Regression': LogisticRegression(max_iter=1000),
    'KNN (K=1)': KNeighborsClassifier(n_neighbors=1),
    'KNN (K=15)': KNeighborsClassifier(n_neighbors=15)
}

for row, (dataset_name, (X, y)) in enumerate(datasets.items()):
    X_scaled = StandardScaler().fit_transform(X)
    X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.3, random_state=42)
    
    for col, (model_name, model) in enumerate(models.items()):
        model.fit(X_train, y_train)
        test_acc = model.score(X_test, y_test)
        plot_decision_boundary(axes[row, col], model, X_scaled, y, 
                               f'{model_name}\n{dataset_name} (Test Acc: {test_acc:.3f})')

plt.suptitle('Decision Boundaries: Logistic Regression vs KNN', fontsize=16, fontweight='bold', y=1.01)
plt.tight_layout()
plt.show()

# --- Probability Calibration Analysis ---
print("=" * 60)
print("PROBABILITY CALIBRATION ANALYSIS")
print("=" * 60)

# Use circles dataset - a hard non-linear problem
X, y = make_circles(n_samples=1000, noise=0.2, factor=0.5, random_state=42)
X_scaled = StandardScaler().fit_transform(X)
X_train, X_test, y_train, y_test = train_test_split(X_scaled, y, test_size=0.5, random_state=42)

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

for ax, (name, model) in zip(axes, [
    ('Logistic Regression', LogisticRegression(max_iter=1000)),
    ('KNN (K=15)', KNeighborsClassifier(n_neighbors=15))
]):
    model.fit(X_train, y_train)
    y_prob = model.predict_proba(X_test)[:, 1]
    
    # Calibration curve
    prob_true, prob_pred = calibration_curve(y_test, y_prob, n_bins=15)
    
    # Brier score (lower is better calibrated)
    brier_score = np.mean((y_prob - y_test)**2)
    
    ax.plot(prob_pred, prob_true, 's-', label=f'Calibration Curve (Brier: {brier_score:.4f})')
    ax.plot([0, 1], [0, 1], 'k--', label='Perfect Calibration')
    ax.set_xlabel('Predicted Probability')
    ax.set_ylabel('True Probability')
    ax.set_title(f'{name}\nProbability Calibration')
    ax.legend()
    ax.grid(True, alpha=0.3)
    
    # Histogram of predicted probabilities
    ax2 = ax.twinx()
    ax2.hist(y_prob, bins=20, alpha=0.2, color='gray', density=True)
    ax2.set_ylabel('Density of Predictions', alpha=0.5)

plt.suptitle('Are Your Probabilities Trustworthy?', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- K Selection Visualization for KNN ---
print("\n--- KNN: Impact of K on Decision Boundary ---")
k_values = [1, 3, 7, 15, 31, 75]
X, y = make_moons(n_samples=300, noise=0.25, random_state=42)
X_scaled = StandardScaler().fit_transform(X)

fig, axes = plt.subplots(2, 3, figsize=(16, 10))
for k, ax in zip(k_values, axes.ravel()):
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_scaled, y)
    
    # Cross-validation to get bias-variance decomposition
    from sklearn.model_selection import cross_val_score
    cv_scores = cross_val_score(knn, X_scaled, y, cv=5)
    
    plot_decision_boundary(ax, knn, X_scaled, y, 
                          f'K = {k}\nCV Accuracy: {cv_scores.mean():.3f} (±{cv_scores.std():.3f})')

plt.suptitle('KNN: The Smoothing Effect of K', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()
```

**Senior Developer Insight:** The decision boundary plots reveal a critical truth: Logistic Regression can only draw straight lines. On the moons dataset, it fails to capture the crescent structure, while KNN adapts perfectly. However, the calibration plot exposes KNN's weakness—its predicted probabilities are poorly calibrated (they tend toward 0 or 1), making them unreliable for risk scoring. In a loan approval system where you need a well-calibrated probability of default, a poorly calibrated KNN could lead to disastrous decisions even if its accuracy is high. Always check Brier score and calibration curves when probabilities matter.

---
