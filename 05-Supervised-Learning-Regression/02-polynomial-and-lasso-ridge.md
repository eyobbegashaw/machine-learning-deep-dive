Real-world data rarely follows a perfect straight line. Polynomial regression adds flexibility, while regularization (Ridge, Lasso, ElasticNet) prevents that flexibility from becoming overfitting. These are the bridge from classical statistics to modern machine learning.

#### Detailed Notes (70%)

- **Polynomial Regression: Adding Flexibility**
  - **Core Idea:** Transform features into polynomial combinations: `[x₁, x₂] → [x₁, x₂, x₁², x₂², x₁x₂]`. The model remains linear-in-parameters, so OLS still works.
  - **The Bias-Variance Tradeoff Revisited:** Higher-degree polynomials reduce bias (can fit training data better) but drastically increase variance (small changes in data cause wild swings in the fitted curve). The model becomes overly sensitive.
  - **Feature Explosion:** With `d` features and degree `p`, you get `O(dᵖ)` features. This is where regularization becomes essential.

- **Regularization: The Cure for Overfitting**
  - Regularization adds a penalty term to the loss function that discourages large coefficients. The general form: `Loss = RSS + λ * Penalty(w)`.
  - **Ridge Regression (L2 Regularization):** `Penalty(w) = Σ wⱼ²`. Shrinks coefficients toward zero but *never exactly to zero*. Great for handling multicollinearity (distributes weight among correlated features) and when you believe all features have *some* predictive power.
  - **Lasso Regression (L1 Regularization):** `Penalty(w) = Σ |wⱼ|`. Shrinks some coefficients *exactly to zero*, performing automatic feature selection. Produces sparse models, which are more interpretable and computationally efficient at inference time.
  - **ElasticNet:** `Penalty(w) = α * Σ |wⱼ| + (1-α) * Σ wⱼ²`. Combines the best of both worlds. The `l1_ratio` parameter controls the mix. Often the best default choice when you don't have strong prior knowledge.

- **The Critical Parameter: λ (alpha in Scikit-learn)**
  - **λ controls the strength of regularization.**
  - `λ = 0`: OLS (unregularized).
  - `λ → ∞`: All coefficients → 0.
  - Finding the optimal λ is the primary modeling task. This is always done via **Cross-Validation** (`RidgeCV`, `LassoCV`, `ElasticNetCV`). Never choose λ manually.

- **Preprocessing is Mandatory:**
  - Regularization penalizes the *magnitude* of coefficients. If Feature A is in dollars (0-1,000,000) and Feature B is a proportion (0-1), Lasso/Ridge will unfairly penalize Feature A more.
  - **Always `StandardScaler` before Ridge/Lasso/ElasticNet.** The only exception is if you have deliberate reasons to penalize features differently and you encode that in the scaling.

#### Code Example: The Full Polynomial-Regularization Pipeline with Model Comparison (30%)

This builds a production-style pipeline that generates polynomial features, scales them, applies multiple regularized models, and visualizes the coefficient paths and cross-validation results.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.linear_model import Ridge, Lasso, ElasticNet, RidgeCV, LassoCV, ElasticNetCV
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_squared_error, r2_score

np.random.seed(42)

# --- Generate Non-Linear Data ---
n = 150
X_raw = np.random.uniform(-3, 3, n).reshape(-1, 1)
# True relationship: y = 0.5*x³ - 2*x² + x + sin(3x) + noise
y_true = 0.5 * X_raw.ravel()**3 - 2 * X_raw.ravel()**2 + X_raw.ravel() + np.sin(3 * X_raw.ravel())
y = y_true + np.random.randn(n) * 2.0

X_train, X_test, y_train, y_test = train_test_split(X_raw, y, test_size=0.2, random_state=42)

# --- 1. Visualize Bias-Variance with Different Polynomial Degrees ---
degrees = [1, 2, 3, 5, 10, 15]
plt.figure(figsize=(16, 10))

for idx, degree in enumerate(degrees, 1):
    # Create pipeline: PolynomialFeatures -> StandardScaler -> Ridge (λ fixed for demo)
    pipe = Pipeline([
        ('poly', PolynomialFeatures(degree=degree, include_bias=False)),
        ('scaler', StandardScaler()),
        ('ridge', Ridge(alpha=1.0))  # Fixed regularization to isolate effect of degree
    ])
    
    pipe.fit(X_train, y_train)
    
    # Predict on a smooth range for visualization
    X_plot = np.linspace(-3.5, 3.5, 500).reshape(-1, 1)
    y_plot_pred = pipe.predict(X_plot)
    
    # Scores
    train_score = pipe.score(X_train, y_train)
    test_score = pipe.score(X_test, y_test)
    
    plt.subplot(2, 3, idx)
    plt.scatter(X_train, y_train, alpha=0.4, s=20, label='Train data')
    plt.scatter(X_test, y_test, alpha=0.6, s=20, label='Test data')
    plt.plot(X_plot, y_plot_pred, 'r-', lw=2, label='Prediction')
    plt.ylim(-15, 15)
    plt.title(f'Degree {degree}\nTrain R²={train_score:.2f}, Test R²={test_score:.2f}')
    if idx == 1:
        plt.legend(loc='upper left')

plt.suptitle('Polynomial Regression: The Bias-Variance Tradeoff', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# --- 2. Compare Lasso, Ridge, and ElasticNet with CV-Optimized Alpha ---
print("=" * 70)
print("REGULARIZED REGRESSION COMPARISON (Degree=10 Polynomial)")
print("=" * 70)

# Use polynomial degree 10 to create an overfitting scenario
poly = PolynomialFeatures(degree=10, include_bias=False)
X_train_poly = poly.fit_transform(X_train)
X_test_poly = poly.transform(X_test)
feature_names = poly.get_feature_names_out(['x'])

# Standardize
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train_poly)
X_test_scaled = scaler.transform(X_test_poly)

# Models with built-in CV for alpha selection
cv_folds = 5
alphas = np.logspace(-3, 3, 100)

models = {
    'Ridge (L2)': RidgeCV(alphas=alphas, cv=cv_folds, store_cv_values=True),
    'Lasso (L1)': LassoCV(alphas=alphas, cv=cv_folds, max_iter=10000),
    'ElasticNet': ElasticNetCV(alphas=alphas, l1_ratio=[.1, .3, .5, .7, .9], 
                                cv=cv_folds, max_iter=10000)
}

results = {}
for name, model in models.items():
    model.fit(X_train_scaled, y_train)
    y_pred = model.predict(X_test_scaled)
    
    # Count selected features
    n_selected = np.sum(np.abs(model.coef_) > 1e-5)
    
    results[name] = {
        'Best Alpha': model.alpha_,
        'Train R²': model.score(X_train_scaled, y_train),
        'Test R²': r2_score(y_test, y_pred),
        'Test RMSE': np.sqrt(mean_squared_error(y_test, y_pred)),
        'Features Selected': n_selected,
        'Total Features': len(model.coef_),
        'Coefficients': model.coef_
    }
    
    if hasattr(model, 'l1_ratio_'):
        results[name]['Best L1 Ratio'] = model.l1_ratio_
    
    print(f"\n--- {name} ---")
    print(f"  Best Alpha: {model.alpha_:.4f}")
    print(f"  Train R²:   {results[name]['Train R²']:.4f}")
    print(f"  Test R²:    {results[name]['Test R²']:.4f}")
    print(f"  Test RMSE:  {results[name]['Test RMSE']:.4f}")
    print(f"  Features:   {n_selected}/{len(model.coef_)}")

# --- 3. Coefficient Profile Visualization ---
fig, axes = plt.subplots(1, 3, figsize=(18, 5))

for ax, (name, result) in zip(axes, results.items()):
    coefs = result['Coefficients']
    colors = ['blue' if c != 0 else 'red' for c in coefs]
    ax.bar(range(len(coefs)), coefs, color=colors, alpha=0.7)
    ax.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
    ax.set_title(f'{name}\n(Selected {result["Features Selected"]}/{result["Total Features"]} features)')
    ax.set_xlabel('Feature Index')
    ax.set_ylabel('Coefficient Value')

plt.suptitle('Coefficient Magnitudes: Lasso vs Ridge vs ElasticNet', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# --- 4. Learning Curve for Best Model ---
from sklearn.model_selection import learning_curve

best_model_name = max(results, key=lambda k: results[k]['Test R²'])
print(f"\nBest model: {best_model_name}")

best_model = Pipeline([
    ('poly', PolynomialFeatures(degree=10, include_bias=False)),
    ('scaler', StandardScaler()),
    ('model', models[best_model_name].__class__(alpha=models[best_model_name].alpha_))
])

train_sizes, train_scores, val_scores = learning_curve(
    best_model, X_raw, y, cv=5, n_jobs=-1,
    train_sizes=np.linspace(0.1, 1.0, 10),
    scoring='neg_mean_squared_error'
)

plt.figure(figsize=(8, 5))
plt.plot(train_sizes, np.sqrt(-train_scores.mean(axis=1)), 'o-', label='Training RMSE')
plt.plot(train_sizes, np.sqrt(-val_scores.mean(axis=1)), 'o-', label='Validation RMSE')
plt.fill_between(train_sizes, 
                 np.sqrt(-train_scores.mean(axis=1) - train_scores.std(axis=1)),
                 np.sqrt(-train_scores.mean(axis=1) + train_scores.std(axis=1)), alpha=0.1)
plt.fill_between(train_sizes,
                 np.sqrt(-val_scores.mean(axis=1) - val_scores.std(axis=1)),
                 np.sqrt(-val_scores.mean(axis=1) + val_scores.std(axis=1)), alpha=0.1)
plt.xlabel('Training Set Size')
plt.ylabel('RMSE')
plt.title(f'Learning Curve: {best_model_name} (Degree=10 Polynomial)')
plt.legend()
plt.grid(True, alpha=0.3)
plt.show()
```

**Senior Developer Insight:** The polynomial degree experiment visually demonstrates the bias-variance tradeoff: degree 1 underfits (high bias), degree 15 oscillates wildly (high variance), and degree 3 follows the true cubic shape. The regularization comparison reveals a fundamental difference: **Lasso selects a sparse model (few non-zero coefficients, red bars), while Ridge keeps all features but shrinks them.** ElasticNet finds a middle ground. For production deployments where inference latency matters, Lasso's sparsity is a massive advantage—fewer features means faster predictions and simpler monitoring. The learning curve confirms whether more data would help (if curves haven't converged) or if we've hit a bottleneck (curves are flat and separated).

---

 