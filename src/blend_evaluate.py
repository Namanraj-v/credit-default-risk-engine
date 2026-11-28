import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from scipy.optimize import minimize
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)

ARTIFACTS_DIR = Path("artifacts")


def compute_metrics(y_true: np.ndarray, y_prob: np.ndarray) -> dict:
    """Compute banking credit-risk evaluation metrics."""
    roc_auc = float(roc_auc_score(y_true, y_prob))
    pr_auc = float(average_precision_score(y_true, y_prob))
    gini = float(2.0 * roc_auc - 1.0)
    fpr, tpr, _ = roc_curve(y_true, y_prob)
    ks_stat = float(np.max(tpr - fpr))
    return {
        "roc_auc": round(roc_auc, 4),
        "pr_auc": round(pr_auc, 4),
        "gini": round(gini, 4),
        "ks_statistic": round(ks_stat, 4),
    }


def optimize_weights(y_true: np.ndarray, oof_lgb: np.ndarray, oof_cat: np.ndarray, oof_nn: np.ndarray):
    """Find non-negative weights summing to 1 that maximize OOF ROC-AUC."""

    def neg_auc(weights):
        w1, w2, w3 = weights
        blend = w1 * oof_lgb + w2 * oof_cat + w3 * oof_nn
        return -roc_auc_score(y_true, blend)

    # 1. Coarse grid warm-start (avoids flat-gradient traps on rank-based ROC-AUC)
    best_w = np.array([1 / 3, 1 / 3, 1 / 3])
    best_loss = neg_auc(best_w)
    grid = np.linspace(0.0, 1.0, 21)
    for w1 in grid:
        for w2 in grid:
            w3 = 1.0 - w1 - w2
            if w3 < -1e-9:
                continue
            w = np.array([w1, w2, max(0.0, w3)])
            loss = neg_auc(w)
            if loss < best_loss:
                best_loss = loss
                best_w = w

    # 2. Polish with SciPy SLSQP
    constraints = {"type": "eq", "fun": lambda w: np.sum(w) - 1.0}
    bounds = [(0.0, 1.0), (0.0, 1.0), (0.0, 1.0)]
    res = minimize(
        neg_auc,
        x0=best_w,
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
        options={"eps": 1e-2, "maxiter": 100},
    )

    # Pick whichever achieved higher AUC (SLSQP vs grid warm-start)
    final_w = res.x if res.fun < best_loss else best_w
    final_w = np.clip(final_w, 0.0, 1.0)
    final_w = final_w / final_w.sum()
    return final_w


def save_roc_pr_plot(y_true, preds_dict: dict, out_path: Path):
    """Save side-by-side ROC and PR curves for README & reporting."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    for name, probs in preds_dict.items():
        fpr, tpr, _ = roc_curve(y_true, probs)
        auc = roc_auc_score(y_true, probs)
        lw = 2.5 if name == "Ensemble" else 1.5
        axes[0].plot(fpr, tpr, lw=lw, label=f"{name} (AUC={auc:.4f})")

        prec, rec, _ = precision_recall_curve(y_true, probs)
        ap = average_precision_score(y_true, probs)
        axes[1].plot(rec, prec, lw=lw, label=f"{name} (PR-AUC={ap:.4f})")

    axes[0].plot([0, 1], [0, 1], "k--", alpha=0.4)
    axes[0].set_title("5-Fold OOF ROC Curve")
    axes[0].set_xlabel("False Positive Rate")
    axes[0].set_ylabel("True Positive Rate")
    axes[0].legend(loc="lower right")
    axes[0].grid(alpha=0.3)

    axes[1].set_title("5-Fold OOF Precision-Recall Curve")
    axes[1].set_xlabel("Recall")
    axes[1].set_ylabel("Precision")
    axes[1].legend(loc="upper right")
    axes[1].grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)


def main():
    y_true = np.load(ARTIFACTS_DIR / "y_true.npy")
    oof_lgb = np.load(ARTIFACTS_DIR / "oof_lgb.npy")
    oof_cat = np.load(ARTIFACTS_DIR / "oof_cat.npy")
    oof_nn = np.load(ARTIFACTS_DIR / "oof_nn.npy")

    assert len(y_true) == len(oof_lgb) == len(oof_cat) == len(oof_nn), "OOF length mismatch!"

    w1, w2, w3 = optimize_weights(y_true, oof_lgb, oof_cat, oof_nn)
    oof_blend = w1 * oof_lgb + w2 * oof_cat + w3 * oof_nn

    metrics = {
        "lightgbm": compute_metrics(y_true, oof_lgb),
        "catboost": compute_metrics(y_true, oof_cat),
        "loannet": compute_metrics(y_true, oof_nn),
        "ensemble": compute_metrics(y_true, oof_blend),
    }

    ensemble_config = {
        "weights": {
            "lightgbm": round(float(w1), 4),
            "catboost": round(float(w2), 4),
            "loannet": round(float(w3), 4),
        }
    }

    with open(ARTIFACTS_DIR / "ensemble_config.json", "w") as f:
        json.dump(ensemble_config, f, indent=2)

    with open(ARTIFACTS_DIR / "metrics.json", "w") as f:
        json.dump(metrics, f, indent=2)

    save_roc_pr_plot(
        y_true,
        {
            "LightGBM": oof_lgb,
            "CatBoost": oof_cat,
            "LoanNet": oof_nn,
            "Ensemble": oof_blend,
        },
        ARTIFACTS_DIR / "roc_pr_curves.png",
    )

    print("Optimal Ensemble Weights:", ensemble_config["weights"])
    print("\n5-Fold OOF Evaluation Summary:")
    print(f"{'Model':<12} | {'ROC-AUC':<8} | {'PR-AUC':<8} | {'Gini':<8} | {'KS-Stat':<8}")
    print("-" * 56)
    for name, m in metrics.items():
        print(
            f"{name:<12} | {m['roc_auc']:<8.4f} | {m['pr_auc']:<8.4f} | "
            f"{m['gini']:<8.4f} | {m['ks_statistic']:<8.4f}"
        )

    best_single = max(
        metrics["lightgbm"]["roc_auc"],
        metrics["catboost"]["roc_auc"],
        metrics["loannet"]["roc_auc"],
    )
    assert metrics["ensemble"]["roc_auc"] >= best_single, "Ensemble should beat or tie best single!"
    print("\nStep 5 PASS! Saved ensemble_config.json, metrics.json, and roc_pr_curves.png.")


if __name__ == "__main__":
    main()