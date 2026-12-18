"""
Part 3 - Tasks 4, 5, 6, and 8:
Leakage-free model training, cross-validation comparison (Random Forest, SVM,
Decision Tree), unseen test evaluation, plot/report generation, Joblib artifact
export, and end-to-end reload + unseen sample prediction validation.
"""

from __future__ import annotations

import json
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from src.feature_engineering import (  # noqa: E402
    DEFAULT_WINDOW_SIZE,
    ENGINEERED_FEATURES_CSV,
    METADATA_COLS_TO_KEEP,
    run_feature_engineering,
)
from src.signal_analysis import detect_target_column  # noqa: E402

MODELS_DIR = PROJECT_ROOT / "models"
GRAPHS_DIR = PROJECT_ROOT / "outputs" / "graphs"
REPORTS_DIR = PROJECT_ROOT / "outputs" / "reports"

MODEL_PATH = MODELS_DIR / "solar_pv_fault_model.pkl"
FEATURES_PATH = MODELS_DIR / "feature_columns.pkl"
METADATA_PATH = MODELS_DIR / "model_metadata.json"
EVAL_REPORT_PATH = REPORTS_DIR / "model_evaluation_report.txt"

RANDOM_STATE = 42


def chronological_grouped_split(
    feat_df: pd.DataFrame,
    target_col: str,
    test_ratio: float = 0.25,
    guard_windows: int = 1,
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """Split each experiment chronologically into Train (75%) and Unseen Test (25%)."""
    train_parts: List[pd.DataFrame] = []
    test_parts: List[pd.DataFrame] = []

    if "experiment_id" in feat_df.columns:
        groups = feat_df.groupby(["experiment_id", target_col], sort=True)
    else:
        groups = feat_df.groupby(target_col, sort=True)

    for _, grp in groups:
        grp = grp.sort_values("window_idx").reset_index(drop=True)
        n = len(grp)
        if n < 4:
            raise ValueError(f"Insufficient windows ({n}) in group to perform train/test split.")

        split_idx = max(1, int(round(n * (1.0 - test_ratio))))
        test_start = min(n - 1, split_idx + guard_windows)
        if test_start <= split_idx and n > 2:
            test_start = split_idx

        train_parts.append(grp.iloc[:split_idx].copy())
        test_parts.append(grp.iloc[test_start:].copy())

    train_df = pd.concat(train_parts, ignore_index=True)
    test_df = pd.concat(test_parts, ignore_index=True)
    return train_df, test_df


def build_candidate_models(random_state: int = RANDOM_STATE) -> Dict[str, Pipeline]:
    """Define candidate sklearn pipelines with leak-free preprocessing."""
    return {
        "RandomForest": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    RandomForestClassifier(
                        n_estimators=200,
                        max_depth=None,
                        min_samples_leaf=2,
                        class_weight="balanced_subsample",
                        random_state=random_state,
                        n_jobs=-1,
                    ),
                ),
            ]
        ),
        "SVM_RBF": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler()),
                (
                    "clf",
                    SVC(
                        kernel="rbf",
                        C=10.0,
                        gamma="scale",
                        class_weight="balanced",
                        probability=True,
                        random_state=random_state,
                    ),
                ),
            ]
        ),
        "DecisionTree": Pipeline(
            [
                ("imputer", SimpleImputer(strategy="median")),
                (
                    "clf",
                    DecisionTreeClassifier(
                        max_depth=15,
                        min_samples_leaf=5,
                        class_weight="balanced",
                        random_state=random_state,
                    ),
                ),
            ]
        ),
    }


def evaluate_models_with_cv(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    groups_train: Optional[pd.Series],
) -> Dict[str, Dict]:
    """Run stratified grouped cross-validation strictly on the training data."""
    n_splits = 5
    cv_results: Dict[str, Dict] = {}

    if groups_train is not None and groups_train.nunique() >= n_splits:
        splitter = StratifiedGroupKFold(n_splits=n_splits)
        split_iter = list(splitter.split(X_train, y_train, groups_train))
        cv_strategy = f"StratifiedGroupKFold(n_splits={n_splits})"
    else:
        min_class_count = int(y_train.value_counts().min())
        eff_splits = min(n_splits, max(2, min_class_count))
        splitter = StratifiedKFold(n_splits=eff_splits, shuffle=True, random_state=RANDOM_STATE)
        split_iter = list(splitter.split(X_train, y_train))
        cv_strategy = f"StratifiedKFold(n_splits={eff_splits})"

    print(f"\n[INFO] Running training-only validation via {cv_strategy}...")
    for name, pipeline in models.items():
        fold_f1: List[float] = []
        fold_acc: List[float] = []
        for tr_idx, val_idx in split_iter:
            X_tr, X_val = X_train.iloc[tr_idx], X_train.iloc[val_idx]
            y_tr, y_val = y_train.iloc[tr_idx], y_train.iloc[val_idx]
            pipeline.fit(X_tr, y_tr)
            preds = pipeline.predict(X_val)
            fold_f1.append(float(f1_score(y_val, preds, average="macro", zero_division=0)))
            fold_acc.append(float(accuracy_score(y_val, preds)))

        cv_results[name] = {
            "cv_strategy": cv_strategy,
            "cv_macro_f1_mean": float(np.mean(fold_f1)),
            "cv_macro_f1_std": float(np.std(fold_f1)),
            "cv_accuracy_mean": float(np.mean(fold_acc)),
            "cv_accuracy_std": float(np.std(fold_acc)),
        }
        print(
            f"  {name:<14} | CV Macro-F1: {cv_results[name]['cv_macro_f1_mean']:.4f} "
            f"+/- {cv_results[name]['cv_macro_f1_std']:.4f} | "
            f"CV Acc: {cv_results[name]['cv_accuracy_mean']:.4f}"
        )

    return cv_results


def evaluate_on_test_set(
    models: Dict[str, Pipeline],
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
    class_labels: List[str],
) -> Tuple[Dict[str, Pipeline], Dict[str, Dict]]:
    """Fit each candidate on full training set and evaluate on unseen test set."""
    fitted_models: Dict[str, Pipeline] = {}
    test_metrics: Dict[str, Dict] = {}

    print("\n[INFO] Evaluating fitted models on unseen test set...")
    for name, pipeline in models.items():
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_test)
        y_train_pred = pipeline.predict(X_train)

        acc = float(accuracy_score(y_test, y_pred))
        prec_macro = float(precision_score(y_test, y_pred, average="macro", zero_division=0))
        rec_macro = float(recall_score(y_test, y_pred, average="macro", zero_division=0))
        f1_macro = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
        f1_weighted = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
        train_acc = float(accuracy_score(y_train, y_train_pred))
        cm = confusion_matrix(y_test, y_pred, labels=class_labels)
        report_txt = classification_report(y_test, y_pred, labels=class_labels, zero_division=0)

        fitted_models[name] = pipeline
        test_metrics[name] = {
            "train_accuracy": train_acc,
            "test_accuracy": acc,
            "precision_macro": prec_macro,
            "recall_macro": rec_macro,
            "f1_macro": f1_macro,
            "f1_weighted": f1_weighted,
            "confusion_matrix": cm.tolist(),
            "classification_report": report_txt,
        }

        print(
            f"  {name:<14} | Test Acc: {acc:.4f} | Precision(M): {prec_macro:.4f} | "
            f"Recall(M): {rec_macro:.4f} | F1(M): {f1_macro:.4f}"
        )

    return fitted_models, test_metrics


def plot_confusion_matrix_heatmap(
    cm: np.ndarray,
    class_labels: List[str],
    model_name: str,
    out_path: Path,
) -> None:
    """Save confusion matrix heatmap for the selected best model."""
    fig, ax = plt.subplots(figsize=(9.5, 7.5))
    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=class_labels,
        yticklabels=class_labels,
        ax=ax,
    )
    ax.set_title(f"Confusion Matrix - {model_name} (Unseen Test Set)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Predicted Fault Class")
    ax.set_ylabel("True Fault Class")
    plt.xticks(rotation=35, ha="right")
    plt.yticks(rotation=0)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved confusion matrix heatmap: {out_path}")


def plot_model_comparison(
    cv_results: Dict[str, Dict],
    test_metrics: Dict[str, Dict],
    out_path: Path,
) -> None:
    """Plot validation Macro-F1 vs test Accuracy and test Macro-F1 across models."""
    model_names = list(test_metrics.keys())
    cv_f1 = [cv_results[m]["cv_macro_f1_mean"] for m in model_names]
    test_acc = [test_metrics[m]["test_accuracy"] for m in model_names]
    test_f1 = [test_metrics[m]["f1_macro"] for m in model_names]

    x = np.arange(len(model_names))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9.5, 5.5))
    b1 = ax.bar(x - width, cv_f1, width, label="CV Macro-F1 (Train Selection)", color="#3182ce")
    b2 = ax.bar(x, test_acc, width, label="Test Accuracy", color="#2f855a")
    b3 = ax.bar(x + width, test_f1, width, label="Test Macro-F1", color="#dd6b20")

    for bars in [b1, b2, b3]:
        for bar in bars:
            h = bar.get_height()
            ax.annotate(
                f"{h:.3f}",
                xy=(bar.get_x() + bar.get_width() / 2, h),
                xytext=(0, 3),
                textcoords="offset points",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax.set_ylim(0, 1.12)
    ax.set_xticks(x)
    ax.set_xticklabels(model_names, fontweight="bold")
    ax.set_ylabel("Score")
    ax.set_title("Model Comparison: Random Forest vs SVM vs Decision Tree", fontsize=13, fontweight="bold")
    ax.grid(axis="y", linestyle="--", alpha=0.4)
    ax.legend()
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved model comparison graph: {out_path}")


def plot_rf_feature_importance(
    rf_pipeline: Pipeline,
    feature_cols: List[str],
    out_path: Path,
    top_n: int = 20,
) -> List[Tuple[str, float]]:
    """Plot top N Random Forest feature importances."""
    rf_clf = rf_pipeline.named_steps["clf"]
    importances = rf_clf.feature_importances_
    pairs = sorted(zip(feature_cols, importances), key=lambda x: x[1], reverse=True)
    top_pairs = pairs[: min(top_n, len(pairs))]

    names = [p[0] for p in reversed(top_pairs)]
    vals = [float(p[1]) for p in reversed(top_pairs)]

    fig, ax = plt.subplots(figsize=(10, 6.5))
    ax.barh(names, vals, color="#2b6cb0")
    ax.set_title(f"Top {len(top_pairs)} Electrical Signal Features (Random Forest)", fontsize=13, fontweight="bold")
    ax.set_xlabel("Gini Feature Importance")
    ax.grid(axis="x", linestyle="--", alpha=0.4)
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[OK] Saved Random Forest feature importance graph: {out_path}")
    return [(n, float(v)) for n, v in top_pairs]


def write_evaluation_report(
    best_model_name: str,
    cv_results: Dict[str, Dict],
    test_metrics: Dict[str, Dict],
    top_features: List[Tuple[str, float]],
    train_shape: Tuple[int, int],
    test_shape: Tuple[int, int],
    out_path: Path,
) -> None:
    """Save comprehensive evaluation metrics and classification reports."""
    lines = [
        "======================================================================",
        "SOLAR PV FAULT DETECTION - MODEL EVALUATION REPORT (PART 3)",
        "======================================================================",
        f"Train feature shape : {train_shape}",
        f"Test feature shape  : {test_shape}",
        f"Best Model Selected : {best_model_name} (selected by highest CV Macro-F1 on training data)",
        "",
        "1. TRAINING CROSS-VALIDATION RESULTS (MODEL SELECTION)",
    ]
    for name, res in cv_results.items():
        lines.append(
            f"   - {name:<14}: Macro-F1={res['cv_macro_f1_mean']:.4f} +/- {res['cv_macro_f1_std']:.4f}, "
            f"Accuracy={res['cv_accuracy_mean']:.4f} +/- {res['cv_accuracy_std']:.4f} ({res['cv_strategy']})"
        )

    lines.extend(["", "2. UNSEEN TEST SET METRICS"])
    for name, m in test_metrics.items():
        lines.append(
            f"   - {name:<14}: Test Acc={m['test_accuracy']:.4f}, "
            f"Precision(Macro)={m['precision_macro']:.4f}, "
            f"Recall(Macro)={m['recall_macro']:.4f}, "
            f"F1(Macro)={m['f1_macro']:.4f}, "
            f"F1(Weighted)={m['f1_weighted']:.4f}, "
            f"[Train Acc={m['train_accuracy']:.4f}]"
        )

    lines.extend(["", f"3. DETAILED CLASSIFICATION REPORT ({best_model_name})"])
    lines.append(test_metrics[best_model_name]["classification_report"])

    lines.append("4. TOP RANDOM FOREST FEATURES")
    for feat, imp in top_features[:15]:
        lines.append(f"   - {feat:<28}: {imp:.5f}")

    out_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"[OK] Saved evaluation report: {out_path}")


def validate_saved_artifacts(
    X_test: pd.DataFrame,
    y_test: pd.Series,
    n_samples: int = 5,
) -> None:
    """Task 8 validation: reload model/features/metadata and predict unseen samples."""
    loaded_model: Pipeline = joblib.load(MODEL_PATH)
    loaded_features: List[str] = joblib.load(FEATURES_PATH)
    loaded_meta: Dict = json.loads(METADATA_PATH.read_text(encoding="utf-8"))

    sample_X = X_test[loaded_features].iloc[:n_samples]
    sample_y = y_test.iloc[:n_samples].tolist()
    preds = loaded_model.predict(sample_X).tolist()
    probs = (
        loaded_model.predict_proba(sample_X).max(axis=1).tolist()
        if hasattr(loaded_model, "predict_proba")
        else [None] * len(preds)
    )

    print("\n" + "-" * 70)
    print("TASK 8: SAVED MODEL RELOAD & UNSEEN PREDICTION VALIDATION")
    print("-" * 70)
    print(f"Loaded model file    : {MODEL_PATH} ({loaded_meta['best_model_name']})")
    print(f"Loaded feature count : {len(loaded_features)}")
    print("Unseen test sample predictions:")
    for idx, (true_lbl, pred_lbl, conf) in enumerate(zip(sample_y, preds, probs)):
        conf_str = f"{conf:.4f}" if conf is not None else "N/A"
        print(f"  Sample {idx + 1}: True={true_lbl:<26} | Predicted={pred_lbl:<26} | Confidence={conf_str}")


def run_training_pipeline() -> None:
    """Execute complete Part 3 ML pipeline."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    GRAPHS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)

    if ENGINEERED_FEATURES_CSV.exists():
        print(f"[INFO] Loading engineered features from {ENGINEERED_FEATURES_CSV}...")
        feat_df = pd.read_csv(ENGINEERED_FEATURES_CSV)
        target_col = detect_target_column(feat_df)
        excluded = set(METADATA_COLS_TO_KEEP) | {target_col}
        feature_cols = [c for c in feat_df.columns if c not in excluded]
    else:
        print("[INFO] Engineered features not found; running feature_engineering.py first...")
        feat_df, feature_cols = run_feature_engineering()
        target_col = detect_target_column(feat_df)

    feat_df = feat_df.dropna(subset=[target_col]).copy()
    train_df, test_df = chronological_grouped_split(feat_df, target_col=target_col)

    X_train = train_df[feature_cols]
    y_train = train_df[target_col].astype(str)
    groups_train = train_df["block_id"] if "block_id" in train_df.columns else None

    X_test = test_df[feature_cols]
    y_test = test_df[target_col].astype(str)
    class_labels = sorted(y_train.unique().tolist())

    print(f"[OK] Train windows: {X_train.shape} | Unseen test windows: {X_test.shape}")
    print(f"[OK] Classes ({len(class_labels)}): {class_labels}")

    candidate_models = build_candidate_models(RANDOM_STATE)
    cv_results = evaluate_models_with_cv(candidate_models, X_train, y_train, groups_train)

    best_model_name = max(cv_results.keys(), key=lambda m: cv_results[m]["cv_macro_f1_mean"])
    print(f"\n[OK] Best model selected via training CV Macro-F1: {best_model_name}")

    fitted_models, test_metrics = evaluate_on_test_set(
        build_candidate_models(RANDOM_STATE),
        X_train,
        y_train,
        X_test,
        y_test,
        class_labels,
    )

    best_pipeline = fitted_models[best_model_name]
    best_cm = np.array(test_metrics[best_model_name]["confusion_matrix"])

    plot_confusion_matrix_heatmap(
        best_cm,
        class_labels,
        best_model_name,
        GRAPHS_DIR / "confusion_matrix_heatmap.png",
    )
    plot_model_comparison(
        cv_results,
        test_metrics,
        GRAPHS_DIR / "model_comparison.png",
    )
    top_features = plot_rf_feature_importance(
        fitted_models["RandomForest"],
        feature_cols,
        GRAPHS_DIR / "random_forest_feature_importance.png",
    )

    write_evaluation_report(
        best_model_name,
        cv_results,
        test_metrics,
        top_features,
        X_train.shape,
        X_test.shape,
        EVAL_REPORT_PATH,
    )

    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(feature_cols, FEATURES_PATH)

    metadata = {
        "best_model_name": best_model_name,
        "selection_criterion": "highest_cv_macro_f1_on_training_set",
        "target_column": target_col,
        "feature_names": feature_cols,
        "num_features": len(feature_cols),
        "class_labels": class_labels,
        "cv_results": cv_results,
        "test_evaluation_metrics": {
            m: {k: v for k, v in vals.items() if k != "classification_report"}
            for m, vals in test_metrics.items()
        },
        "training_config": {
            "random_state": RANDOM_STATE,
            "window_size_samples": DEFAULT_WINDOW_SIZE,
            "split_method": "chronological_grouped_75_25_with_guard_buffer",
            "train_windows": int(len(X_train)),
            "test_windows": int(len(X_test)),
        },
        "saved_at_utc": datetime.now(timezone.utc).isoformat(),
    }
    METADATA_PATH.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    print(f"[OK] Saved final model   : {MODEL_PATH}")
    print(f"[OK] Saved feature list  : {FEATURES_PATH}")
    print(f"[OK] Saved model metadata: {METADATA_PATH}")

    validate_saved_artifacts(X_test, y_test)


if __name__ == "__main__":
    try:
        run_training_pipeline()
    except Exception as exc:
        print(f"[ERROR] {exc}", file=sys.stderr)
        sys.exit(1)
