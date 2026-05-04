"""
Generate training curves figure for thesis.
Figure 1: EfficientNet-B0 Training Curves — 17 epochs
"""

import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
HISTORY_PATH = PROJECT_ROOT / "models" / "training_history.json"
OUTPUT_DIR = PROJECT_ROOT / "reports" / "figures" / "training"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Load training history
with open(HISTORY_PATH) as f:
    history = json.load(f)

epochs = np.arange(1, 18)
train_loss = history["train_loss"]
val_loss = history["val_loss"]
train_acc = history["train_acc"]
val_acc = history["val_acc"]

# Create figure with 2x2 subplots
fig, axes = plt.subplots(2, 2, figsize=(14, 10))
fig.suptitle("Figure 1: Courbes d'entraînement EfficientNet-B0 — 17 époques", 
             fontsize=16, fontweight="bold", y=0.995)

# ===== Plot 1: Training & Validation Loss (Large) =====
ax1 = axes[0, 0]
ax1.plot(epochs, train_loss, 'o-', linewidth=2.5, markersize=6, label="Perte d'entraînement", color="#2E86AB")
ax1.plot(epochs, val_loss, 's-', linewidth=2.5, markersize=6, label="Perte de validation", color="#A23B72")

# Mark best checkpoint (epoch 10, val_loss=0.2187)
ax1.scatter([10], [val_loss[9]], s=300, marker='*', color='green', zorder=5, edgecolor='darkgreen', linewidth=2, label='Meilleur checkpoint (époque 10)')
ax1.annotate('Meilleur\n(0.2187)', xy=(10, val_loss[9]), xytext=(10.5, 0.35),
            fontsize=10, fontweight='bold', color='darkgreen',
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))

# Mark early stopping (epoch 17)
ax1.axvline(x=17, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Arrêt anticipé (époque 17)')

# Mark phase 2 transition (epoch 6)
ax1.axvline(x=5.5, color='orange', linestyle=':', linewidth=2, alpha=0.6)
ax1.text(5.5, 0.55, 'Phase 2:\nDégel du backbone', fontsize=9, ha='center', 
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax1.set_xlabel("Époque", fontsize=11, fontweight="bold")
ax1.set_ylabel("Perte (Loss)", fontsize=11, fontweight="bold")
ax1.set_title("Perte d'entraînement vs Validation", fontsize=12, fontweight="bold")
ax1.grid(True, alpha=0.3, linestyle=':')
ax1.legend(loc='upper right', fontsize=10)
ax1.set_xlim([0.5, 17.5])
ax1.set_xticks(np.arange(1, 18, 2))

# ===== Plot 2: Training & Validation Accuracy (Large) =====
ax2 = axes[0, 1]
ax2.plot(epochs, train_acc, 'o-', linewidth=2.5, markersize=6, label="Précision d'entraînement", color="#2E86AB")
ax2.plot(epochs, val_acc, 's-', linewidth=2.5, markersize=6, label="Précision de validation", color="#A23B72")

# Mark best checkpoint accuracy
best_val_acc = val_acc[9]  # epoch 10
ax2.scatter([10], [best_val_acc], s=300, marker='*', color='green', zorder=5, edgecolor='darkgreen', linewidth=2)
ax2.annotate(f'Meilleur\n({best_val_acc:.2%})', xy=(10, best_val_acc), xytext=(10.5, 0.88),
            fontsize=10, fontweight='bold', color='darkgreen',
            arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2))

# Mark early stopping
ax2.axvline(x=17, color='red', linestyle='--', linewidth=2, alpha=0.7, label='Arrêt anticipé (époque 17)')

# Mark phase 2 transition
ax2.axvline(x=5.5, color='orange', linestyle=':', linewidth=2, alpha=0.6)
ax2.text(5.5, 0.77, 'Phase 2:\nDégel', fontsize=9, ha='center',
         bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.8))

ax2.set_xlabel("Époque", fontsize=11, fontweight="bold")
ax2.set_ylabel("Précision (Accuracy)", fontsize=11, fontweight="bold")
ax2.set_title("Précision d'entraînement vs Validation", fontsize=12, fontweight="bold")
ax2.grid(True, alpha=0.3, linestyle=':')
ax2.legend(loc='lower right', fontsize=10)
ax2.set_xlim([0.5, 17.5])
ax2.set_xticks(np.arange(1, 18, 2))
ax2.set_ylim([0.7, 1.0])

# ===== Plot 3: Loss Detail (zoomed, bottom left) =====
ax3 = axes[1, 0]
ax3.plot(epochs, train_loss, 'o-', linewidth=2, markersize=5, label="Perte d'entraînement", color="#2E86AB")
ax3.plot(epochs, val_loss, 's-', linewidth=2, markersize=5, label="Perte de validation", color="#A23B72")
ax3.scatter([10], [val_loss[9]], s=250, marker='*', color='green', zorder=5, edgecolor='darkgreen', linewidth=2)
ax3.set_ylabel("Perte (Loss)", fontsize=10, fontweight="bold")
ax3.set_title("Zoom: Perte détaillée", fontsize=11, fontweight="bold")
ax3.grid(True, alpha=0.3, linestyle=':')
ax3.legend(loc='upper right', fontsize=9)
ax3.set_xlim([0.5, 17.5])
ax3.set_xticks(np.arange(1, 18, 2))

# ===== Plot 4: Training Dynamics Summary (bottom right) =====
ax4 = axes[1, 1]
ax4.axis('off')

# Create summary text box
summary_text = """
RÉSUMÉ DE L'ENTRAÎNEMENT

Architecture: EfficientNet-B0 (ImageNet pré-entraîné)
Optimiseur: Adam (poids decay=1e-4)
Planification LR: ReduceLROnPlateau (patient=3)

PHASE 1 (Époque 1-5): Backbone gelé
  • Taux d'apprentissage: 2e-3 (tête)
  • Convergence rapide sur features pré-entraînées

PHASE 2 (Époque 6-17): Backbone dégelé
  • Taux d'apprentissage: 1e-4 (backbone) + 2e-3 (tête)
  • Saut dramatique: +13% précision d'entraînement à époque 6

CHECKPOINT OPTIMAL:
  • Époque 10 (arrêt patient = 7 epochs)
  • Perte de validation: 0.2187
  • Précision de validation: 93.78%

ARRÊT ANTICIPÉ:
  • Époque 17 (no improvement for 7 epochs)
  • Overfitting détecté: perte val oscille
  • Meilleur checkpoint restauré pour l'évaluation
"""

ax4.text(0.05, 0.95, summary_text, transform=ax4.transAxes,
        fontsize=9, verticalalignment='top', family='monospace',
        bbox=dict(boxstyle='round', facecolor='lightyellow', alpha=0.8, pad=1))

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves_figure1.png", dpi=300, bbox_inches='tight')
print(f"✅ Figure saved: {OUTPUT_DIR / 'training_curves_figure1.png'}")

# Also create a high-quality version for printing
fig2, axes2 = plt.subplots(1, 2, figsize=(16, 6))
fig2.suptitle("Figure 1: Courbes d'entraînement EfficientNet-B0 — 17 époques, early stopping à époque 17, meilleur checkpoint à époque 10", 
             fontsize=14, fontweight="bold", y=1.00)

# Loss curve
ax_loss = axes2[0]
ax_loss.plot(epochs, train_loss, 'o-', linewidth=3, markersize=8, label="Perte d'entraînement", color="#2E86AB")
ax_loss.plot(epochs, val_loss, 's-', linewidth=3, markersize=8, label="Perte de validation", color="#A23B72")
ax_loss.scatter([10], [val_loss[9]], s=400, marker='*', color='green', zorder=5, edgecolor='darkgreen', linewidth=2.5, label='Meilleur checkpoint (époque 10)')
ax_loss.axvline(x=17, color='red', linestyle='--', linewidth=2.5, alpha=0.7, label='Arrêt anticipé (époque 17)')
ax_loss.axvline(x=5.5, color='orange', linestyle=':', linewidth=2.5, alpha=0.6, label='Phase 2: Dégel du backbone')
ax_loss.annotate(f'Best: {val_loss[9]:.4f}', xy=(10, val_loss[9]), xytext=(10.8, 0.32),
                fontsize=11, fontweight='bold', color='darkgreen',
                arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2.5))
ax_loss.set_xlabel("Époque", fontsize=12, fontweight="bold")
ax_loss.set_ylabel("Perte de validation (Loss)", fontsize=12, fontweight="bold")
ax_loss.set_title("(a) Perte d'entraînement et validation", fontsize=13, fontweight="bold")
ax_loss.grid(True, alpha=0.4, linestyle=':')
ax_loss.legend(loc='upper right', fontsize=11, framealpha=0.95)
ax_loss.set_xlim([0.5, 17.5])
ax_loss.set_xticks(np.arange(1, 18, 2))

# Accuracy curve
ax_acc = axes2[1]
ax_acc.plot(epochs, train_acc, 'o-', linewidth=3, markersize=8, label="Précision d'entraînement", color="#2E86AB")
ax_acc.plot(epochs, val_acc, 's-', linewidth=3, markersize=8, label="Précision de validation", color="#A23B72")
best_val_acc_val = val_acc[9]
ax_acc.scatter([10], [best_val_acc_val], s=400, marker='*', color='green', zorder=5, edgecolor='darkgreen', linewidth=2.5, label='Meilleur checkpoint (époque 10)')
ax_acc.axvline(x=17, color='red', linestyle='--', linewidth=2.5, alpha=0.7, label='Arrêt anticipé (époque 17)')
ax_acc.axvline(x=5.5, color='orange', linestyle=':', linewidth=2.5, alpha=0.6, label='Phase 2: Dégel du backbone')
ax_acc.annotate(f'Best: {best_val_acc_val:.2%}', xy=(10, best_val_acc_val), xytext=(10.8, 0.89),
               fontsize=11, fontweight='bold', color='darkgreen',
               arrowprops=dict(arrowstyle='->', color='darkgreen', lw=2.5))
ax_acc.set_xlabel("Époque", fontsize=12, fontweight="bold")
ax_acc.set_ylabel("Précision (Accuracy)", fontsize=12, fontweight="bold")
ax_acc.set_title("(b) Précision d'entraînement et validation", fontsize=13, fontweight="bold")
ax_acc.grid(True, alpha=0.4, linestyle=':')
ax_acc.legend(loc='lower right', fontsize=11, framealpha=0.95)
ax_acc.set_xlim([0.5, 17.5])
ax_acc.set_xticks(np.arange(1, 18, 2))
ax_acc.set_ylim([0.7, 1.0])

plt.tight_layout()
plt.savefig(OUTPUT_DIR / "training_curves_figure1_publication.png", dpi=300, bbox_inches='tight')
print(f"✅ Publication version saved: {OUTPUT_DIR / 'training_curves_figure1_publication.png'}")

plt.close('all')
print("\n✅ All figures generated successfully!")
