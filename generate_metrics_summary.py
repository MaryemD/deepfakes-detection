"""
Generate metrics summary figure for thesis (Figure 4).
Left panel: Per-class metrics (Precision, Recall, F1)
Right panel: 7 scalar metrics with color coding (green/orange/red)
"""

import matplotlib.pyplot as plt
import numpy as np

# ===== Metrics Data =====
# From confusion matrix: TN=1612, FP=150, FN=84, TP=1480

# Real class metrics (when Real is treated as positive class)
precision_real = 1612 / (1612 + 84)  # 95.04%
recall_real = 1612 / (1612 + 150)    # 91.48%
f1_real = 2 * (precision_real * recall_real) / (precision_real + recall_real)  # 93.21%

# Deepfake class metrics (from document)
precision_deepfake = 0.9080
recall_deepfake = 0.9463
f1_deepfake = 0.9267

# 7 scalar metrics
metrics_scalar = {
    'Accuracy': 0.9296,
    'Precision': precision_deepfake,
    'Recall': recall_deepfake,
    'F1-Score': f1_deepfake,
    'ROC-AUC': 0.9809,
    'Specificity': recall_real,
    'Balanced Accuracy': (recall_deepfake + recall_real) / 2
}

# Color function: green (≥0.90), orange (≥0.80), red (<0.80)
def get_color(value):
    if value >= 0.90:
        return '#2ecc71'  # green
    elif value >= 0.80:
        return '#f39c12'  # orange
    else:
        return '#e74c3c'  # red

# ===== Figure Creation =====
fig = plt.figure(figsize=(16, 8))
fig.suptitle("Figure 4 : Synthèse des métriques d'évaluation au niveau frame — split test FF++ (c23)",
             fontsize=15, fontweight="bold", y=0.98)

# ===== LEFT PANEL: Per-Class Grouped Bars =====
ax1 = plt.subplot(1, 2, 1)

classes = ['Real', 'Deepfake']
metrics_names = ['Précision', 'Rappel', 'F1-Score']

x = np.arange(len(classes))
width = 0.25

precision_vals = [precision_real, precision_deepfake]
recall_vals = [recall_real, recall_deepfake]
f1_vals = [f1_real, f1_deepfake]

bars1 = ax1.bar(x - width, precision_vals, width, label='Précision', color='#3498db', edgecolor='black', linewidth=1.5)
bars2 = ax1.bar(x, recall_vals, width, label='Rappel', color='#e74c3c', edgecolor='black', linewidth=1.5)
bars3 = ax1.bar(x + width, f1_vals, width, label='F1-Score', color='#2ecc71', edgecolor='black', linewidth=1.5)

# Add value labels on bars
for bars in [bars1, bars2, bars3]:
    for bar in bars:
        height = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                f'{height:.2%}', ha='center', va='bottom', fontsize=10, fontweight='bold')

ax1.set_ylabel('Score', fontsize=12, fontweight='bold')
ax1.set_title('(a) Métriques par classe', fontsize=13, fontweight='bold')
ax1.set_xticks(x)
ax1.set_xticklabels(classes, fontsize=11)
ax1.legend(fontsize=11, loc='lower right')
ax1.set_ylim([0.85, 1.0])
ax1.grid(axis='y', alpha=0.3, linestyle=':')
ax1.axhline(y=0.90, color='green', linestyle='--', linewidth=1.5, alpha=0.5, label='Seuil 0.90')
ax1.axhline(y=0.80, color='orange', linestyle='--', linewidth=1.5, alpha=0.5, label='Seuil 0.80')

# ===== RIGHT PANEL: 7 Scalar Metrics Horizontal Bars =====
ax2 = plt.subplot(1, 2, 2)

metrics_list = list(metrics_scalar.keys())
values = list(metrics_scalar.values())
colors = [get_color(v) for v in values]

# Sort by value (descending) for better visualization
sorted_indices = np.argsort(values)[::-1]
metrics_sorted = [metrics_list[i] for i in sorted_indices]
values_sorted = [values[i] for i in sorted_indices]
colors_sorted = [colors[i] for i in sorted_indices]

y_pos = np.arange(len(metrics_sorted))
bars = ax2.barh(y_pos, values_sorted, color=colors_sorted, edgecolor='black', linewidth=1.5)

# Add value labels and color legend
for i, (bar, val) in enumerate(zip(bars, values_sorted)):
    ax2.text(val - 0.02, bar.get_y() + bar.get_height()/2., 
            f'{val:.2%}', ha='right', va='center', fontsize=11, fontweight='bold', color='white')

ax2.set_yticks(y_pos)
ax2.set_yticklabels(metrics_sorted, fontsize=11)
ax2.set_xlabel('Score', fontsize=12, fontweight='bold')
ax2.set_title('(b) Métriques scalaires classées', fontsize=13, fontweight='bold')
ax2.set_xlim([0.75, 1.0])
ax2.grid(axis='x', alpha=0.3, linestyle=':')

# Add color legend
from matplotlib.patches import Patch
legend_elements = [
    Patch(facecolor='#2ecc71', edgecolor='black', label='≥ 0.90 (Excellent)'),
    Patch(facecolor='#f39c12', edgecolor='black', label='≥ 0.80 (Bon)'),
    Patch(facecolor='#e74c3c', edgecolor='black', label='< 0.80 (Acceptable)')
]
ax2.legend(handles=legend_elements, loc='lower right', fontsize=10)

# Add threshold lines
ax2.axvline(x=0.90, color='green', linestyle='--', linewidth=1.5, alpha=0.5)
ax2.axvline(x=0.80, color='orange', linestyle='--', linewidth=1.5, alpha=0.5)

plt.tight_layout()
plt.savefig('reports/figures/training/metrics_summary.png', dpi=300, bbox_inches='tight')
print(f"✅ Figure 4 saved: reports/figures/training/metrics_summary.png")

# Create a detailed table version as well
print("\n" + "="*70)
print("TABLEAU: Métriques de Performance au Niveau Frame (Test FF++ C23)")
print("="*70)
print(f"\nMétriques par classe:")
print(f"  Real:     Précision={precision_real:.2%}, Rappel={recall_real:.2%}, F1={f1_real:.2%}")
print(f"  Deepfake: Précision={precision_deepfake:.2%}, Rappel={recall_deepfake:.2%}, F1={f1_deepfake:.2%}")
print(f"\nMétriques scalaires:")
for metric, value in sorted(metrics_scalar.items(), key=lambda x: x[1], reverse=True):
    status = "🟢" if value >= 0.90 else "🟠" if value >= 0.80 else "🔴"
    print(f"  {status} {metric:.<25} {value:.4f} ({value:.2%})")

plt.close()
