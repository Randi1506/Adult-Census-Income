from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict

import joblib
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.tree import DecisionTreeClassifier

from preprocessing import PreprocessingConfig, fit_transform_data


@dataclass
class TrainingConfig:
    models_dir: Path = Path("models")
    random_state: int = 42
    selection_metric: str = "f1"  # 'f1', 'recall', atau 'precision'


def get_models(random_state: int = 42) -> Dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=random_state,
        ),
        "decision_tree": DecisionTreeClassifier(
            max_depth=12,
            min_samples_leaf=10,
            class_weight="balanced",
            random_state=random_state,
        ),
        "random_forest": RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_leaf=5,
            class_weight="balanced",
            n_jobs=-1,
            random_state=random_state,
        ),
        "gradient_boosting": GradientBoostingClassifier(
            n_estimators=150,
            learning_rate=0.1,
            max_depth=4,
            random_state=random_state,
        ),
    }


def train_all_models(
    prep_config: PreprocessingConfig | None = None,
    train_config: TrainingConfig | None = None,
) -> Dict[str, object]:
    p_cfg = prep_config or PreprocessingConfig()
    t_cfg = train_config or TrainingConfig()
    t_cfg.models_dir.mkdir(parents=True, exist_ok=True)

    data = fit_transform_data(config=p_cfg)
    X_train, y_train = data["X_train"], data["y_train"]
    X_test, y_test = data["X_test"], data["y_test"]

    models = get_models(random_state=t_cfg.random_state)
    trained_models: Dict[str, object] = {}
    quick_scores: Dict[str, Dict[str, float]] = {}

    for name, estimator in models.items():
        estimator.fit(X_train, y_train)
        y_pred_test = estimator.predict(X_test)

        precision = precision_score(y_test, y_pred_test, zero_division=0)
        recall = recall_score(y_test, y_pred_test, zero_division=0)
        f1 = f1_score(y_test, y_pred_test, zero_division=0)

        quick_scores[name] = {
            "precision": float(precision),
            "recall": float(recall),
            "f1": float(f1),
        }
        trained_models[name] = estimator

        model_path = t_cfg.models_dir / f"{name}.joblib"
        joblib.dump(estimator, model_path)

    joblib.dump(data["preprocessor"], t_cfg.models_dir / "preprocessor.joblib")
    joblib.dump(
        {
            "feature_names": data["feature_names"],
            "raw_columns": list(data["X_train_raw"].columns),
            "target_col": data["target_col"],
        },
        t_cfg.models_dir / "metadata.joblib",
    )

    best_name = max(
        quick_scores.keys(),
        key=lambda k: quick_scores[k].get(t_cfg.selection_metric, quick_scores[k]["f1"]),
    )
    joblib.dump(trained_models[best_name], t_cfg.models_dir / "best_model.joblib")

    return {
        "models": trained_models,
        "scores": quick_scores,
        "best_model_name": best_name,
        "data": data,
    }


if __name__ == "__main__":
    result = train_all_models()
    print("=== RINGKASAN AWAL MODEL (DATA TEST) ===")
    for model_name, metrics in result["scores"].items():
        print(
            f"{model_name:20s} | "
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )
    print(f"\nModel terbaik sementara ({TrainingConfig.selection_metric}): {result['best_model_name']}")