import os
import json
import time
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    roc_curve
)

from preprocess import (
    load_raw_data,
    binary_encode_labels,
    build_preprocessor,
    get_feature_names,
    FEATURE_COLUMNS
)
from models import create_logistic_regression, create_random_forest

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_DIR = os.path.join(BASE_DIR, "data")
MODELS_DIR = os.path.join(BASE_DIR, "saved_models")
OUTPUTS_DIR = os.path.join(BASE_DIR, "outputs")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(OUTPUTS_DIR, exist_ok=True)


def evaluate_model(name, model, X_test, y_test):
    """Computes comprehensive evaluation metrics and returns probability scores."""
    print(f"\n--- Evaluating {name} ---")
    start_time = time.time()
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None
    inference_time = time.time() - start_time

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred, zero_division=0)
    rec = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else 0.0
    cm = confusion_matrix(y_test, y_pred)

    print(f"Accuracy:  {acc * 100:.2f}%")
    print(f"Precision: {prec * 100:.2f}%")
    print(f"Recall:    {rec * 100:.2f}%")
    print(f"F1-Score:  {f1 * 100:.2f}%")
    print(f"ROC-AUC:   {auc:.4f}")
    print(f"Inference Time for {len(X_test):,} samples: {inference_time:.3f}s")

    return {
        "name": name,
        "accuracy": acc,
        "precision": prec,
        "recall": rec,
        "f1": f1,
        "roc_auc": auc,
        "confusion_matrix": cm.tolist(),
        "y_pred": y_pred,
        "y_proba": y_proba
    }


def plot_confusion_matrices(results, y_test, output_path):
    """Plots side-by-side confusion matrices for both models."""
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for ax, res in zip(axes, results):
        cm = np.array(res["confusion_matrix"])
        sns.heatmap(
            cm,
            annot=True,
            fmt="d",
            cmap="Blues",
            ax=ax,
            xticklabels=["Normal (0)", "Anomaly (1)"],
            yticklabels=["Normal (0)", "Anomaly (1)"]
        )
        ax.set_title(f"{res['name']} - Confusion Matrix", fontsize=13, fontweight="bold")
        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)
    
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved confusion matrices plot to: {output_path}")


def plot_roc_curves(results, y_test, output_path):
    """Plots overlayed ROC curves for both models."""
    plt.figure(figsize=(8, 6))
    for res in results:
        if res["y_proba"] is not None:
            fpr, tpr, _ = roc_curve(y_test, res["y_proba"])
            plt.plot(fpr, tpr, lw=2, label=f"{res['name']} (AUC = {res['roc_auc']:.4f})")
    
    plt.plot([0, 1], [0, 1], color="gray", lw=1.5, linestyle="--", label="Random Chance (0.50)")
    plt.xlim([0.0, 1.0])
    plt.ylim([0.0, 1.05])
    plt.xlabel("False Positive Rate (FPR)", fontsize=11)
    plt.ylabel("True Positive Rate (TPR / Recall)", fontsize=11)
    plt.title("ROC Curve: Logistic Regression vs Random Forest", fontsize=13, fontweight="bold")
    plt.legend(loc="lower right", fontsize=10)
    plt.grid(True, linestyle=":", alpha=0.6)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved ROC curves plot to: {output_path}")


def plot_feature_importance(rf_model, feature_names, output_path, top_n=15):
    """Plots top N most important features from the Random Forest."""
    importances = rf_model.feature_importances_
    indices = np.argsort(importances)[::-1][:top_n]
    top_features = [feature_names[i] for i in indices]
    top_scores = importances[indices]

    plt.figure(figsize=(10, 6))
    sns.barplot(x=top_scores, y=top_features, palette="viridis")
    plt.title(f"Top {top_n} Most Important Network Features (Random Forest)", fontsize=13, fontweight="bold")
    plt.xlabel("Gini Feature Importance", fontsize=11)
    plt.ylabel("Feature", fontsize=11)
    plt.tight_layout()
    plt.savefig(output_path, dpi=300)
    plt.close()
    print(f"Saved feature importance plot to: {output_path}")


def main():
    print("=" * 60)
    print(" NETWORK ANOMALY DETECTION: TRAINING PIPELINE ")
    print("=" * 60)

    train_path = os.path.join(DATA_DIR, "KDDTrain+.txt")
    test_path = os.path.join(DATA_DIR, "KDDTest+.txt")

    print("1. Loading raw training and testing data...")
    df_train = load_raw_data(train_path)
    df_test = load_raw_data(test_path)
    print(f"   Train samples: {len(df_train):,} | Test samples: {len(df_test):,}")

    # Binary label extraction
    X_train_raw, y_train = binary_encode_labels(df_train)
    X_test_raw, y_test = binary_encode_labels(df_test)

    print(f"   Train class balance: Normal={sum(y_train == 0):,} ({sum(y_train == 0)/len(y_train)*100:.1f}%), "
          f"Anomaly={sum(y_train == 1):,} ({sum(y_train == 1)/len(y_train)*100:.1f}%)")
    print(f"   Test class balance:  Normal={sum(y_test == 0):,} ({sum(y_test == 0)/len(y_test)*100:.1f}%), "
          f"Anomaly={sum(y_test == 1):,} ({sum(y_test == 1)/len(y_test)*100:.1f}%)")

    print("\n2. Fitting preprocessing pipeline (StandardScaler + OneHotEncoder)...")
    preprocessor = build_preprocessor()
    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    feature_names = get_feature_names(preprocessor)
    print(f"   Processed feature space: {X_train.shape[1]} features after encoding.")

    # Save a clean sample test CSV for web app demonstration (50 rows)
    sample_df = X_test_raw.iloc[:100].copy()
    sample_csv_path = os.path.join(MODELS_DIR, "sample_test.csv")
    sample_df.to_csv(sample_csv_path, index=False)
    print(f"   Saved demo test sample to: {sample_csv_path}")

    # Train Logistic Regression
    print("\n3. Training Logistic Regression...")
    lr_start = time.time()
    lr_model = create_logistic_regression()
    lr_model.fit(X_train, y_train)
    print(f"   Logistic Regression trained in {time.time() - lr_start:.2f}s")

    # Train Random Forest
    print("\n4. Training Random Forest Classifier...")
    rf_start = time.time()
    rf_model = create_random_forest()
    rf_model.fit(X_train, y_train)
    print(f"   Random Forest trained in {time.time() - rf_start:.2f}s")

    # Evaluation
    lr_res = evaluate_model("Logistic Regression", lr_model, X_test, y_test)
    rf_res = evaluate_model("Random Forest", rf_model, X_test, y_test)

    # Save plots
    cm_plot_path = os.path.join(OUTPUTS_DIR, "confusion_matrices.png")
    plot_confusion_matrices([lr_res, rf_res], y_test, cm_plot_path)

    roc_plot_path = os.path.join(OUTPUTS_DIR, "roc_curves.png")
    plot_roc_curves([lr_res, rf_res], y_test, roc_plot_path)

    fi_plot_path = os.path.join(OUTPUTS_DIR, "feature_importance.png")
    plot_feature_importance(rf_model, feature_names, fi_plot_path)

    # Save models & metadata
    print("\n5. Serializing models & artifacts...")
    joblib.dump(preprocessor, os.path.join(MODELS_DIR, "preprocessor.joblib"))
    joblib.dump(lr_model, os.path.join(MODELS_DIR, "logistic_regression.joblib"))
    joblib.dump(rf_model, os.path.join(MODELS_DIR, "random_forest.joblib"))

    # Save metrics JSON for the web app to display
    clean_metrics = {
        "logistic_regression": {k: v for k, v in lr_res.items() if k not in ["y_pred", "y_proba"]},
        "random_forest": {k: v for k, v in rf_res.items() if k not in ["y_pred", "y_proba"]},
        "n_train": len(X_train),
        "n_test": len(X_test),
        "n_features": len(feature_names),
        "feature_names": feature_names[:20]  # top 20
    }
    with open(os.path.join(MODELS_DIR, "metrics.json"), "w") as f:
        json.dump(clean_metrics, f, indent=4)
    print(f"   All models and metrics saved successfully in {MODELS_DIR}")
    print("\n" + "=" * 60)
    print(" TRAINING & EVALUATION COMPLETED SUCCESSFULLY ")
    print("=" * 60)


if __name__ == "__main__":
    main()

