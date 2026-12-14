from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)

from preprocessing import PreprocessingConfig, fit_transform_data


@dataclass
class EvaluationConfig:
    models_dir: Path = Path("models")
    output_dir: Path = Path("evaluations")
    model_names: List[str] = (
        "logistic_regression",
        "decision_tree",
        "random_forest",
        "gradient_boosting",
    )


def _get_positive_scores(estimator: object, X: np.ndarray) -> np.ndarray | None:
    if hasattr(estimator, "predict_proba"):
        proba = estimator.predict_proba(X)
        return proba[:, 1]
    if hasattr(estimator, "decision_function"):
        return estimator.decision_function(X)
    return None


def evaluate_models(
    prep_config: PreprocessingConfig | None = None,
    eval_config: EvaluationConfig | None = None,
) -> pd.DataFrame:
    p_cfg = prep_config or PreprocessingConfig()
    e_cfg = eval_config or EvaluationConfig()
    e_cfg.output_dir.mkdir(parents=True, exist_ok=True)

    data = fit_transform_data(config=p_cfg)
    X_test, y_test = data["X_test"], data["y_test"]

    rows: List[Dict[str, object]] = []
    cms: Dict[str, np.ndarray] = {}
    roc_data: Dict[str, tuple[np.ndarray, np.ndarray, float]] = {}
    report_lines: List[str] = ["=== CLASSIFICATION REPORT (DATA TEST) ===\n"]

    for name in e_cfg.model_names:
        model_path = e_cfg.models_dir / f"{name}.joblib"
        if not model_path.exists():
            continue

        model = joblib.load(model_path)
        y_pred = model.predict(X_test)
        scores = _get_positive_scores(model, X_test)

        acc = accuracy_score(y_test, y_pred)
        prec = precision_score(y_test, y_pred, zero_division=0)
        rec = recall_score(y_test, y_pred, zero_division=0)
        f1 = f1_score(y_test, y_pred, zero_division=0)
        roc_auc = roc_auc_score(y_test, scores) if scores is not None else np.nan

        rows.append(
            {
                "model": name,
                "accuracy": round(float(acc), 4),
                "precision": round(float(prec), 4),
                "recall": round(float(rec), 4),
                "f1_score": round(float(f1), 4),
                "roc_auc": round(float(roc_auc), 4) if not np.isnan(roc_auc) else np.nan,
            }
        )

        cms[name] = confusion_matrix(y_test, y_pred)
        if scores is not None and not np.isnan(roc_auc):
            fpr, tpr, _ = roc_curve(y_test, scores)
            roc_data[name] = (fpr, tpr, float(roc_auc))

        report_lines.append(f"--- {name} ---")
        report_lines.append(
            classification_report(
                y_test,
                y_pred,
                target_names=["<=50K (0)", ">50K (1)"],
                digits=4,
                zero_division=0,
            )
        )

    metrics_df = pd.DataFrame(rows).sort_values(by="f1_score", ascending=False).reset_index(drop=True)
    metrics_df.to_csv(e_cfg.output_dir / "ringkasan_metrik.csv", index=False)

    with open(e_cfg.output_dir / "classification_report.txt", "w", encoding="utf-8") as f:
        f.write("\n".join(report_lines))

    if cms:
        plot_confusion_matrices(cms, e_cfg.output_dir / "confusion_matrices.png")
    if roc_data:
        plot_roc_curves(roc_data, e_cfg.output_dir / "roc_curves.png")

    return metrics_df


def plot_confusion_matrices(cms: Dict[str, np.ndarray], save_path: Path) -> None:
    n = len(cms)
    cols = 2
    rows_grid = (n + 1) // 2
    fig, axes = plt.subplots(rows_grid, cols, figsize=(11, 4.5 * rows_grid))
    axes_flat = np.array(axes).reshape(-1)

    labels = ["<=50K", ">50K"]
    for idx, (name, cm) in enumerate(cms.items()):
        ax = axes_flat[idx]
        im = ax.imshow(cm, cmap="Blues")
        ax.set_title(f"Confusion Matrix: {name}")
        ax.set_xticks(range(len(labels)))
        ax.set_yticks(range(len(labels)))
        ax.set_xticklabels(labels)
        ax.set_yticklabels(labels)
        ax.set_xlabel("Prediksi")
        ax.set_ylabel("Aktual")

        thresh = cm.max() / 2.0 if cm.size > 0 else 0
        for r in range(cm.shape[0]):
            for c in range(cm.shape[1]):
                color = "white" if cm[r, c] > thresh else "black"
                ax.text(c, r, f"{cm[r, c]:,}", ha="center", va="center", color=color)

        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for j in range(len(cms), len(axes_flat)):
        axes_flat[j].axis("off")

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


def plot_roc_curves(roc_data: Dict[str, tuple[np.ndarray, np.ndarray, float]], save_path: Path) -> None:
    fig, ax = plt.subplots(figsize=(8, 6))
    for name, (fpr, tpr, auc_val) in roc_data.items():
        ax.plot(fpr, tpr, linewidth=2, label=f"{name} (AUC = {auc_val:.4f})")

    ax.plot([0, 1], [0, 1], linestyle="--", color="gray", label="Baseline (AUC = 0.5000)")
    ax.set_title("Perbandingan ROC Curve pada Data Test")
    ax.set_xlabel("False Positive Rate (1 - Specificity)")
    ax.set_ylabel("True Positive Rate (Recall)")
    ax.legend(loc="lower right")
    ax.grid(alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close(fig)


if __name__ == "__main__":
    df_metrics = evaluate_models()
    print("=== TABEL EVALUASI MODEL (DATA TEST) ===")
    print(df_metrics.to_string(index=False))
    if not df_metrics.empty:
        print(f"\nModel terbaik berdasarkan F1-score: {df_metrics.iloc[0]['model']}")