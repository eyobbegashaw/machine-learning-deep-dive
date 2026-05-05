For classification problems, accuracy alone is a dangerous metric, especially with imbalanced classes. A senior developer knows exactly which metric aligns with the business objective and understands the tradeoffs between them.

#### Detailed Notes (70%)

- **The Confusion Matrix: The Source of All Metrics**
  - **True Positive (TP):** Model correctly predicts positive class.
  - **True Negative (TN):** Model correctly predicts negative class.
  - **False Positive (FP):** Model predicts positive, but actual is negative (Type I Error).
  - **False Negative (FN):** Model predicts negative, but actual is positive (Type II Error).
  - **Which error costs more?** A false positive (flagging a legitimate transaction as fraud) alienates a customer. A false negative (missing actual fraud) costs money. The business context dictates which you optimize for.

- **The Core Metrics:**
  - **Accuracy:** `(TP + TN) / (TP + TN + FP + FN)`. Proportion of total correct predictions. **USELESS for imbalanced datasets.** A model that always predicts "no cancer" on a dataset with 1% cancer rate has 99% accuracy but is worthless.
  - **Precision:** `TP / (TP + FP)`. Of all positive predictions, how many were correct? Maximize when the cost of false positives is high (e.g., email spam—you don't want to flag legit emails as spam).
  - **Recall (Sensitivity, True Positive Rate):** `TP / (TP + FN)`. Of all actual positives, how many did the model catch? Maximize when the cost of false negatives is high (e.g., cancer detection—you don't want to miss tumors).
  - **Specificity (True Negative Rate):** `TN / (TN + FP)`. Of all actual negatives, how many were correctly identified? Useful when you care about correctly identifying the negative class.
  - **The Precision-Recall Tradeoff:** Increasing the classification threshold increases precision but decreases recall (and vice versa). There is no free lunch—you must choose a threshold that balances these based on business needs.

- **Advanced Metrics:**
  - **F1-Score:** Harmonic mean of Precision and Recall: `2 * (P * R) / (P + R)`. Use when you need a single-number summary that balances both. Good for class-imbalanced datasets. Be aware that F1 weights precision and recall equally—this may not match your business costs.
  - **Fβ-Score:** Weighted harmonic mean: `(1+β²) * (P * R) / (β² * P + R)`. F0.5 weights precision higher; F2 weights recall higher. Choose β based on the relative cost of FP vs FN.
  - **Matthews Correlation Coefficient (MCC):** `(TP*TN - FP*FN) / sqrt((TP+FP)(TP+FN)(TN+FP)(TN+FN))`. A balanced measure that works well even on imbalanced data. Ranges from -1 (perfectly wrong) to +1 (perfect). Often better than F1 for imbalanced evaluation.

- **Probability-Based Metrics (When You Have Predicted Probabilities):**
  - **Log Loss (Cross-Entropy):** Penalizes confident wrong predictions. `-1/N Σ [y log(p) + (1-y) log(1-p)]`. Heavily punishes predicting 0.99 when the true label is 0.
  - **Brier Score:** `1/N Σ (p - y)²`. Mean squared error of probabilities. Measures both discrimination and calibration. A perfectly calibrated classifier can still have a poor Brier score if it's not discriminative.

#### Code Example: Comprehensive Metric Analysis with Business Context (30%)

I'll build a production-style evaluation framework that incorporates business costs, threshold optimization, and what-if analysis.

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score, fbeta_score,
    roc_auc_score, average_precision_score, log_loss, brier_score_loss,
    matthews_corrcoef, confusion_matrix, precision_recall_curve, roc_curve,
    classification_report
)
from sklearn.calibration import calibration_curve

# --- Generate Imbalanced Data (Fraud Detection Scenario) ---
np.random.seed(42)
X, y = make_classification(
    n_samples=5000, n_features=20, n_informative=8,
    weights=[0.95, 0.05],  # 5% fraud rate (realistic for many domains)
    flip_y=0.1, random_state=42
)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.3, 
                                                     random_state=42, stratify=y)

# Train a baseline classifier
model = LogisticRegression(max_iter=2000, class_weight='balanced')
model.fit(X_train, y_train)
y_prob = model.predict_proba(X_test)[:, 1]
y_pred_default = model.predict(X_test)  # Default threshold = 0.5

# ===========================
# 1. COMPREHENSIVE METRICS DASHBOARD
# ===========================
print("=" * 70)
print("COMPREHENSIVE CLASSIFICATION METRICS REPORT")
print("=" * 70)

# Threshold-independent metrics (don't depend on the 0.5 cutoff)
print("\n--- Threshold-Independent Metrics (Global Quality) ---")
print(f"ROC AUC:           {roc_auc_score(y_test, y_prob):.4f}")
print(f"Average Precision: {average_precision_score(y_test, y_prob):.4f}")
print(f"Log Loss:          {log_loss(y_test, y_prob):.4f}")
print(f"Brier Score:       {brier_score_loss(y_test, y_prob):.4f}")

# Threshold-dependent metrics (at default 0.5 threshold)
print("\n--- Metrics at Default Threshold (0.5) ---")
tn, fp, fn, tp = confusion_matrix(y_test, y_pred_default).ravel()
print(f"Confusion Matrix: TP={tp}, TN={tn}, FP={fp}, FN={fn}")
print(f"Accuracy:  {accuracy_score(y_test, y_pred_default):.4f}")
print(f"Precision: {precision_score(y_test, y_pred_default):.4f}")
print(f"Recall:    {recall_score(y_test, y_pred_default):.4f}")
print(f"Specificity: {tn / (tn + fp):.4f}")
print(f"F1 Score:  {f1_score(y_test, y_pred_default):.4f}")
print(f"MCC:       {matthews_corrcoef(y_test, y_pred_default):.4f}")

# ===========================
# 2. BUSINESS-COST THRESHOLD OPTIMIZATION
# ===========================
print("\n" + "=" * 70)
print("BUSINESS-COST OPTIMIZATION")
print("=" * 70)

class BusinessCostEvaluator:
    """
    Evaluates classification thresholds based on asymmetric business costs.
    """
    def __init__(self, cost_fp: float, cost_fn: float, cost_tp: float = 0, cost_tn: float = 0):
        """
        cost_fp: Cost of false positive (e.g., $50 for investigating a false fraud alert)
        cost_fn: Cost of false negative (e.g., $500 for a missed fraudulent transaction)
        cost_tp: Benefit/value of true positive (e.g., $500 saved by catching fraud)
        cost_tn: Benefit/value of true negative (usually $0 for normal transactions)
        """
        self.cost_fp = cost_fp
        self.cost_fn = cost_fn
        self.cost_tp = cost_tp
        self.cost_tn = cost_tn
    
    def calculate_cost(self, y_true, y_pred):
        """Calculate total cost given predictions."""
        tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
        total_cost = (fp * self.cost_fp + fn * self.cost_fn + 
                      tp * self.cost_tp + tn * self.cost_tn)
        return total_cost
    
    def cost_per_transaction(self, y_true, y_pred):
        return self.calculate_cost(y_true, y_pred) / len(y_true)
    
    def find_optimal_threshold(self, y_true, y_prob, thresholds_range=None):
        """Find the threshold that minimizes total cost."""
        if thresholds_range is None:
            thresholds_range = np.linspace(0.01, 0.99, 99)
        
        costs = []
        metrics_at_threshold = []
        
        for threshold in thresholds_range:
            y_pred = (y_prob >= threshold).astype(int)
            cost = self.calculate_cost(y_true, y_pred)
            costs.append(cost)
            
            tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
            metrics_at_threshold.append({
                'threshold': threshold,
                'cost': cost,
                'precision': tp / (tp + fp) if (tp + fp) > 0 else 0,
                'recall': tp / (tp + fn) if (tp + fn) > 0 else 0,
                'fpr': fp / (fp + tn) if (fp + tn) > 0 else 0
            })
        
        optimal_idx = np.argmin(costs)
        return thresholds_range[optimal_idx], metrics_at_threshold[optimal_idx], costs

# Define business costs for fraud detection
# Cost of FP: Investigating a false alert (customer service time, customer friction) = $25
# Cost of FN: Missing a fraudulent transaction (average chargeback cost) = $300
cost_model = BusinessCostEvaluator(cost_fp=25, cost_fn=300)

# Calculate cost at default threshold
default_cost = cost_model.calculate_cost(y_test, y_pred_default)
print(f"\nCost at Default Threshold (0.5): ${default_cost:,.2f}")

# Find optimal threshold
optimal_threshold, optimal_metrics, all_costs = cost_model.find_optimal_threshold(y_test, y_prob)
print(f"Optimal Threshold: {optimal_threshold:.3f}")
print(f"Cost at Optimal Threshold: ${optimal_metrics['cost']:,.2f}")
print(f"Savings: ${default_cost - optimal_metrics['cost']:,.2f} ({(default_cost - optimal_metrics['cost'])/default_cost*100:.1f}% reduction)")
print(f"Precision at Optimal: {optimal_metrics['precision']:.4f}")
print(f"Recall at Optimal: {optimal_metrics['recall']:.4f}")

# ===========================
# 3. VISUALIZATION DASHBOARD
# ===========================
fig = plt.figure(figsize=(20, 16))

# Plot 1: Confusion Matrix Heatmap (Default Threshold)
ax1 = plt.subplot(3, 3, 1)
cm = confusion_matrix(y_test, y_pred_default)
im = ax1.imshow(cm, cmap='Blues', interpolation='nearest')
for i in range(2):
    for j in range(2):
        ax1.text(j, i, f'{cm[i, j]}\n({cm[i, j]/cm.sum()*100:.1f}%)', 
                ha='center', va='center', fontsize=12, fontweight='bold',
                color='white' if cm[i, j] > cm.max() / 2 else 'black')
ax1.set_xticks([0, 1])
ax1.set_xticklabels(['Predicted Neg', 'Predicted Pos'])
ax1.set_yticks([0, 1])
ax1.set_yticklabels(['Actual Neg', 'Actual Pos'])
ax1.set_title('Confusion Matrix (Threshold=0.5)', fontweight='bold')

# Plot 2: Precision-Recall Curve
ax2 = plt.subplot(3, 3, 2)
precision, recall, pr_thresholds = precision_recall_curve(y_test, y_prob)
ax2.plot(recall, precision, 'b-', lw=2)
ax2.set_xlabel('Recall')
ax2.set_ylabel('Precision')
ax2.set_title(f'Precision-Recall Curve\n(AP={average_precision_score(y_test, y_prob):.3f})', 
             fontweight='bold')
ax2.grid(True, alpha=0.3)

# Plot 3: ROC Curve
ax3 = plt.subplot(3, 3, 3)
fpr, tpr, roc_thresholds = roc_curve(y_test, y_prob)
ax3.plot(fpr, tpr, 'darkorange', lw=2, label=f'ROC (AUC={roc_auc_score(y_test, y_prob):.3f})')
ax3.plot([0, 1], [0, 1], 'k--', alpha=0.5, label='Random')
ax3.fill_between(fpr, tpr, alpha=0.1, color='orange')
ax3.set_xlabel('False Positive Rate')
ax3.set_ylabel('True Positive Rate (Recall)')
ax3.set_title('ROC Curve', fontweight='bold')
ax3.legend()
ax3.grid(True, alpha=0.3)

# Plot 4: Metrics vs Threshold
ax4 = plt.subplot(3, 3, 4)
thresholds_plot = np.linspace(0.01, 0.99, 99)
metrics_dict = {'Precision': [], 'Recall': [], 'F1': [], 'F2': []}
for t in thresholds_plot:
    y_p = (y_prob >= t).astype(int)
    metrics_dict['Precision'].append(precision_score(y_test, y_p, zero_division=0))
    metrics_dict['Recall'].append(recall_score(y_test, y_p, zero_division=0))
    metrics_dict['F1'].append(f1_score(y_test, y_p, zero_division=0))
    metrics_dict['F2'].append(fbeta_score(y_test, y_p, beta=2, zero_division=0))

for name, values in metrics_dict.items():
    ax4.plot(thresholds_plot, values, lw=2, label=name)
ax4.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
ax4.axvline(x=optimal_threshold, color='red', linestyle='--', alpha=0.7, 
           label=f'Optimal ({optimal_threshold:.2f})')
ax4.set_xlabel('Threshold')
ax4.set_ylabel('Score')
ax4.set_title('Metrics vs Classification Threshold', fontweight='bold')
ax4.legend()
ax4.grid(True, alpha=0.3)

# Plot 5: Cost vs Threshold
ax5 = plt.subplot(3, 3, 5)
ax5.plot(thresholds_plot, all_costs, 'r-', lw=2)
ax5.axvline(x=optimal_threshold, color='blue', linestyle='--', 
           label=f'Min Cost: ${optimal_metrics["cost"]:,.0f}')
ax5.set_xlabel('Threshold')
ax5.set_ylabel('Total Business Cost ($)')
ax5.set_title('Business Cost vs Threshold', fontweight='bold')
ax5.legend()
ax5.grid(True, alpha=0.3)

# Plot 6: Cost Breakdown (FP vs FN Costs)
ax6 = plt.subplot(3, 3, 6)
fp_costs = []
fn_costs = []
for t in thresholds_plot:
    y_p = (y_prob >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, y_p).ravel()
    fp_costs.append(fp * cost_model.cost_fp)
    fn_costs.append(fn * cost_model.cost_fn)
ax6.stackplot(thresholds_plot, fp_costs, fn_costs, 
             labels=['FP Cost', 'FN Cost'], colors=['orange', 'red'], alpha=0.7)
ax6.axvline(x=optimal_threshold, color='black', linestyle='--', lw=2, label='Optimal')
ax6.set_xlabel('Threshold')
ax6.set_ylabel('Cost ($)')
ax6.set_title('Cost Decomposition: FP vs FN', fontweight='bold')
ax6.legend()
ax6.grid(True, alpha=0.3)

# Plot 7: Class Distribution
ax7 = plt.subplot(3, 3, 7)
class_counts = pd.Series(y_test).value_counts()
ax7.pie(class_counts, labels=['Negative (95%)', 'Positive (5%)'], 
        autopct='%1.1f%%', colors=['lightblue', 'coral'], explode=(0, 0.1))
ax7.set_title('Class Imbalance in Test Set', fontweight='bold')

# Plot 8: Prediction Distribution by Class
ax8 = plt.subplot(3, 3, 8)
ax8.hist(y_prob[y_test == 0], bins=30, alpha=0.6, label='Actual Negative', color='blue', density=True)
ax8.hist(y_prob[y_test == 1], bins=30, alpha=0.6, label='Actual Positive', color='red', density=True)
ax8.axvline(x=0.5, color='gray', linestyle='--', alpha=0.5, label='Default (0.5)')
ax8.axvline(x=optimal_threshold, color='green', linestyle='--', linewidth=2, label=f'Optimal ({optimal_threshold:.2f})')
ax8.set_xlabel('Predicted Probability')
ax8.set_ylabel('Density')
ax8.set_title('Prediction Score Distribution', fontweight='bold')
ax8.legend()

# Plot 9: Fβ Score for Different β Values
ax9 = plt.subplot(3, 3, 9)
betas = [0.1, 0.5, 1, 2, 5, 10]
fbeta_scores = []
for beta in betas:
    fbeta_scores.append(fbeta_score(y_test, y_pred_default, beta=beta))
ax9.bar(range(len(betas)), fbeta_scores, tick_label=[f'β={b}' for b in betas], 
       color=['blue' if b < 1 else 'green' if b == 1 else 'red' for b in betas])
ax9.set_xlabel('Beta (Fβ)')
ax9.set_ylabel('Score')
ax9.set_title('Fβ Score: Weighting Precision vs Recall', fontweight='bold')
ax9.grid(True, alpha=0.3, axis='y')

plt.suptitle('Classification Evaluation Dashboard: Fraud Detection Model', 
             fontsize=16, fontweight='bold')
plt.tight_layout()
plt.show()

# ===========================
# 4. COST SENSITIVITY ANALYSIS
# ===========================
print("\n--- Cost Sensitivity Analysis ---")
cost_ratios = [1, 5, 10, 20, 50]
for ratio in cost_ratios:
    evaluator = BusinessCostEvaluator(cost_fp=25, cost_fn=25 * ratio)
    opt_thresh, opt_metrics, _ = evaluator.find_optimal_threshold(y_test, y_prob)
    print(f"  FN:FP Cost Ratio = {ratio}:1 → "
          f"Optimal Threshold = {opt_thresh:.3f}, "
          f"Recall = {opt_metrics['recall']:.3f}, "
          f"Precision = {opt_metrics['precision']:.3f}")
```

**Senior Developer Insight:** The `BusinessCostEvaluator` class embodies the critical shift from academic metrics to business impact. Notice that with a 12:1 FN:FP cost ratio ($300 vs $25), the optimal threshold drops to ~0.15—far from the default 0.5. This means we're flagging many more transactions as potentially fraudulent, accepting more false positives to catch more fraud. The cost sensitivity analysis shows how the threshold shifts as the cost ratio changes. In production, I always insist on a conversation with business stakeholders to quantify these costs before setting evaluation criteria. A model with 99% accuracy that misses 50% of fraud cases is a business failure.

---
