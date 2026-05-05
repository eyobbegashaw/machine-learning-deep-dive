The confusion matrix is the atomic unit of classification evaluation. The F1-score is its most popular summary, but it has subtle properties that can mislead the unwary. This section provides a rigorous examination.

#### Detailed Notes (70%)

- **The Confusion Matrix Beyond Binary:**
  - **Multi-class confusion matrices:** An N×N grid where `cm[i, j]` counts how many instances of true class `i` were predicted as class `j`. The diagonal contains correct predictions.
  - **Normalization:** Always consider normalizing confusion matrices. Row normalization shows recall per class; column normalization shows precision per class. Raw counts can be misleading with class imbalance.
  - **Per-class metrics:** For multi-class problems, always compute precision, recall, and F1 *per class*. A single macro-average can hide a model that fails completely on minority classes.

- **F1-Score: The Harmonic Mean's Hidden Behavior:**
  - The harmonic mean `2PR/(P+R)` pulls the overall score closer to the *lower* of P and R. If P=1.0 and R=0.1, F1 ≈ 0.18 (much closer to 0.1 than the arithmetic mean of 0.55). This penalizes models with extreme imbalances between precision and recall.
  - **Micro vs Macro vs Weighted Averaging:**
    - **Micro:** Computes metrics globally by counting total TP, FP, FN across all classes. Tends to be dominated by large classes.
    - **Macro:** Computes metrics per class and takes unweighted average. Gives equal weight to each class, regardless of size. Use when all classes are equally important.
    - **Weighted:** Computes metrics per class and takes average weighted by class support (number of instances). Useful for imbalanced data where you want to reflect class frequencies.
  - When the F1-score can be misleading: If you don't know the relative cost of FP vs FN, the equal weighting of F1 is arbitrary. Always prefer the business-cost analysis from the previous section.

- **The Prevalence Threshold: When F1 Fails**
  - On highly imbalanced datasets, even a high F1 can be deceiving. The prevalence threshold (PT) is the point where F1 exceeds accuracy: positive class proportion < 1/(1+F1) for a given recall.
  - For extremely rare events (e.g., <0.1% positive rate), neither F1 nor accuracy is reliable. Use precision at top-K, lift curves, or area under the precision-recall curve instead.

#### Code Example: Multi-class Confusion Matrix Analysis with Error Analysis (30%)

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import confusion_matrix, classification_report

# --- Multi-class Data (Digits) ---
digits = load_digits()
X, y = digits.data, digits.target
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                     random_state=42, stratify=y)

model = RandomForestClassifier(n_estimators=200, random_state=42)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)

# ===========================
# 1. RAW AND NORMALIZED CONFUSION MATRICES
# ===========================
cm_raw = confusion_matrix(y_test, y_pred)
cm_row_norm = cm_raw.astype('float') / cm_raw.sum(axis=1)[:, np.newaxis]
cm_col_norm = cm_raw.astype('float') / cm_raw.sum(axis=0)[np.newaxis, :]

fig, axes = plt.subplots(1, 3, figsize=(18, 5.5))

# Raw counts
sns.heatmap(cm_raw, annot=True, fmt='d', cmap='Blues', ax=axes[0], 
            xticklabels=digits.target_names, yticklabels=digits.target_names,
            cbar_kws={'label': 'Count'})
axes[0].set_title('Confusion Matrix (Raw Counts)', fontweight='bold')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('True')

# Row-normalized (Recall per class)
sns.heatmap(cm_row_norm, annot=True, fmt='.2f', cmap='Greens', ax=axes[1],
            xticklabels=digits.target_names, yticklabels=digits.target_names,
            vmin=0, vmax=1, cbar_kws={'label': 'Recall'})
axes[1].set_title('Row-Normalized (Recall per Class)', fontweight='bold')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('True')

# Error-only (off-diagonal) normalized
cm_errors = cm_raw.copy()
np.fill_diagonal(cm_errors, 0)  # Zero out correct predictions
cm_errors_norm = cm_errors.astype('float') / cm_errors.sum(axis=1, keepdims=True)
cm_errors_norm = np.nan_to_num(cm_errors_norm, 0)

sns.heatmap(cm_errors_norm, annot=True, fmt='.2f', cmap='Reds', ax=axes[2],
            xticklabels=digits.target_names, yticklabels=digits.target_names,
            vmin=0, vmax=1, cbar_kws={'label': 'Error Distribution'})
axes[2].set_title('Error Distribution\n(Where do mistakes go?)', fontweight='bold')
axes[2].set_xlabel('Predicted')
axes[2].set_ylabel('True')

plt.suptitle('Multi-Class Confusion Matrix Analysis: Digits Classification', 
             fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 2. PER-CLASS METRICS DEEP DIVE
# ===========================
print("=" * 60)
print("PER-CLASS METRICS ANALYSIS")
print("=" * 60)

# Extract per-class metrics from the confusion matrix
per_class = {}
for i in range(10):
    tp = cm_raw[i, i]
    fp = cm_raw[:, i].sum() - tp
    fn = cm_raw[i, :].sum() - tp
    tn = cm_raw.sum() - tp - fp - fn
    
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    
    per_class[i] = {
        'Precision': precision, 'Recall': recall, 'F1': f1, 
        'Specificity': specificity, 'Support': cm_raw[i, :].sum()
    }

df_per_class = pd.DataFrame(per_class).T
print(df_per_class.round(4))
print(f"\nMacro Avg F1: {df_per_class['F1'].mean():.4f}")
print(f"Micro Avg F1: {f1_score(y_test, y_pred, average='micro'):.4f}")
print(f"Weighted Avg F1: {f1_score(y_test, y_pred, average='weighted'):.4f}")

# ===========================
# 3. ERROR ANALYSIS: CONFUSED PAIRS
# ===========================
print("\n--- Most Confused Digit Pairs ---")
errors = []
for i in range(10):
    for j in range(10):
        if i != j and cm_raw[i, j] > 0:
            errors.append({
                'True': i, 'Predicted': j, 'Count': cm_raw[i, j],
                'Error Rate (%)': (cm_raw[i, j] / cm_raw[i, :].sum()) * 100
            })

errors_df = pd.DataFrame(errors).sort_values('Count', ascending=False)
print(errors_df.head(10).to_string(index=False))

# ===========================
# 4. MISCLASSIFICATION VISUALIZATION
# ===========================
# Find examples where model was most confident but wrong
confidence = np.max(y_prob, axis=1)
predicted_classes = np.argmax(y_prob, axis=1)
misclassified_mask = predicted_classes != y_test

# Sort misclassified examples by confidence (most confident mistakes first)
misclassified_indices = np.where(misclassified_mask)[0]
misclassified_confidence = confidence[misclassified_mask]
sorted_indices = misclassified_indices[np.argsort(-misclassified_confidence)]

fig, axes = plt.subplots(3, 5, figsize=(12, 8))
axes = axes.ravel()

for i in range(15):
    idx = sorted_indices[i]
    axes[i].imshow(X_test[idx].reshape(8, 8), cmap='gray')
    axes[i].set_title(f'True: {y_test[idx]}, Pred: {predicted_classes[idx]}\n'
                      f'Conf: {confidence[idx]:.2f}', fontsize=9)
    axes[i].axis('off')

plt.suptitle('Top 15 Most Confident Misclassifications', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 5. F1 SCORE DECOMPOSITION FOR BINARY CASE
# ===========================
# Create a highly imbalanced binary case
np.random.seed(42)
n_samples = 10000
p_pos = 0.02  # 2% positive class
y_binary = np.random.binomial(1, p_pos, n_samples)
# Simulate predictions with fixed precision and recall
# Model A: High precision, low recall
# Model B: Low precision, high recall
# Model C: Balanced

fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Plot 1: F1 contour plot in precision-recall space
precision_grid = np.linspace(0.05, 1.0, 50)
recall_grid = np.linspace(0.05, 1.0, 50)
P, R = np.meshgrid(precision_grid, recall_grid)
F1 = 2 * P * R / (P + R)

ax = axes[0]
contour = ax.contourf(P, R, F1, levels=20, cmap='YlOrRd')
cs = ax.contour(P, R, F1, levels=[0.3, 0.5, 0.7, 0.9], colors='black', linewidths=1.5)
ax.clabel(cs, inline=True, fontsize=10, fmt='%.1f')
ax.set_xlabel('Precision')
ax.set_ylabel('Recall')
ax.set_title('F1 Score as a Function of Precision and Recall', fontweight='bold')
plt.colorbar(contour, ax=ax, label='F1 Score')

# Plot 2: Comparison of different averaging strategies
ax = axes[1]
models = ['Model A\n(High P, Low R)', 'Model B\n(Low P, High R)', 'Model C\n(Balanced)']
ps = [0.9, 0.3, 0.6]
rs = [0.3, 0.9, 0.6]
f1s = [2*p*r/(p+r) for p, r in zip(ps, rs)]
arith_means = [(p+r)/2 for p, r in zip(ps, rs)]

x = np.arange(len(models))
width = 0.25
ax.bar(x - width/2, ps, width, label='Precision', color='blue', alpha=0.7)
ax.bar(x + width/2, rs, width, label='Recall', color='red', alpha=0.7)
ax.scatter(x, f1s, s=150, marker='*', color='gold', edgecolors='black', 
          linewidths=1.5, zorder=5, label='F1 (Harmonic)')
ax.scatter(x, arith_means, s=100, marker='D', color='green', edgecolors='black', 
          linewidths=1, zorder=4, label='Arithmetic Mean', alpha=0.7)
ax.set_xticks(x)
ax.set_xticklabels(models)
ax.set_ylabel('Score')
ax.set_title('F1 vs Arithmetic Mean: The Penalty of Imbalance', fontweight='bold')
ax.legend()
ax.grid(True, alpha=0.3, axis='y')

plt.suptitle('Understanding the F1 Score', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.show()

print("\n--- F1 Score Behavior ---")
for name, p, r in zip(models, ps, rs):
    f1 = 2 * p * r / (p + r)
    am = (p + r) / 2
    print(f"{name}: P={p:.2f}, R={r:.2f} → F1={f1:.3f}, Arith Mean={am:.3f} "
          f"(Penalty: {am - f1:.3f})")
```

**Senior Developer Insight:** The F1 contour plot reveals a critical property: F1 is asymmetric—it penalizes disproportionate P and R more harshly than the arithmetic mean. Model A (P=0.9, R=0.3) has F1=0.45 while Model C (P=0.6, R=0.6) has F1=0.60, even though both have the same arithmetic mean. The error-normalized confusion matrix (showing only where errors go) is a diagnostic I use in every project review—it immediately reveals systematic confusions (e.g., 4↔9, 3↔8 in digits) that point to feature engineering or data quality issues. The "most confident misclassifications" visualization is a practical debugging tool: if the model is highly confident yet wrong, those examples deserve human review—they often reveal labeling errors or out-of-distribution samples.

---
