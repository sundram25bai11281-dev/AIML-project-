"""
Student Wellness & Burnout Classifier
======================================
BYOP Project | AI & ML Course | VIT Bhopal University

Classifies next-day burnout risk (Low / Medium / High) from daily habit metrics.
"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")           # headless — no display needed
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    classification_report, confusion_matrix,
    ConfusionMatrixDisplay, accuracy_score, roc_auc_score
)
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")
np.random.seed(42)

# ──────────────────────────────────────────────────────────────────────────────
# 1.  SYNTHETIC DATASET GENERATION
# ──────────────────────────────────────────────────────────────────────────────

def generate_dataset(n_samples: int = 1200) -> pd.DataFrame:
    """
    Simulate realistic daily habit logs for university students.

    Features
    --------
    sleep_hours          : Hours of sleep last night        (4 – 10 h)
    study_hours          : Hours spent studying/coding      (0 – 14 h)
    screen_time_hours    : Non-study screen time (phone/TV) (0 – 8 h)
    exercise_minutes     : Physical activity duration        (0 – 90 min)
    meals_per_day        : Proper meals eaten                (1 – 4)
    social_interactions  : Meaningful social events          (0 – 6)
    stress_level         : Self-reported stress (1–10)
    caffeine_intake      : Cups of tea/coffee                (0 – 6)
    mood_score           : Self-reported mood (1–10)
    assignment_deadlines : Pending deadlines today           (0 – 5)
    """

    sleep         = np.clip(np.random.normal(6.8,  1.4, n_samples), 3, 10)
    study         = np.clip(np.random.normal(6.0,  2.5, n_samples), 0, 14)
    screen        = np.clip(np.random.normal(3.5,  1.5, n_samples), 0,  8)
    exercise      = np.clip(np.random.normal(28,   20,  n_samples), 0, 90)
    meals         = np.clip(np.random.randint(1, 5,      n_samples).astype(float), 1, 4)
    social        = np.clip(np.random.randint(0, 7,      n_samples).astype(float), 0, 6)
    stress        = np.clip(np.random.normal(5.5,  2.0, n_samples), 1, 10)
    caffeine      = np.clip(np.random.normal(2.5,  1.5, n_samples), 0,  6)
    mood          = np.clip(np.random.normal(6.0,  1.8, n_samples), 1, 10)
    deadlines     = np.clip(np.random.randint(0, 6,      n_samples).astype(float), 0, 5)

    # --- Burnout score (domain-informed composite) ---
    burnout_score = (
          (10 - sleep)     * 1.8
        + study            * 0.9
        + screen           * 0.7
        + (90 - exercise)  * 0.05
        + (4 - meals)      * 1.2
        + (6 - social)     * 0.6
        + stress           * 1.5
        + caffeine         * 0.4
        + (10 - mood)      * 1.3
        + deadlines        * 1.1
        + np.random.normal(0, 2, n_samples)      # natural noise
    )

    # Thresholds → 3 balanced classes
    low_thresh  = np.percentile(burnout_score, 40)
    high_thresh = np.percentile(burnout_score, 75)

    labels = np.where(burnout_score <= low_thresh, "Low",
             np.where(burnout_score <= high_thresh, "Medium", "High"))

    df = pd.DataFrame({
        "sleep_hours":         np.round(sleep, 1),
        "study_hours":         np.round(study, 1),
        "screen_time_hours":   np.round(screen, 1),
        "exercise_minutes":    np.round(exercise, 0).astype(int),
        "meals_per_day":       meals.astype(int),
        "social_interactions": social.astype(int),
        "stress_level":        np.round(stress, 1),
        "caffeine_intake":     np.round(caffeine, 1),
        "mood_score":          np.round(mood, 1),
        "assignment_deadlines":deadlines.astype(int),
        "burnout_risk":        labels,
    })

    return df


# ──────────────────────────────────────────────────────────────────────────────
# 2.  EXPLORATORY DATA ANALYSIS  (saves plots)
# ──────────────────────────────────────────────────────────────────────────────

def run_eda(df: pd.DataFrame, out_dir: str = "plots") -> None:
    os.makedirs(out_dir, exist_ok=True)
    feature_cols = [c for c in df.columns if c != "burnout_risk"]
    palette = {"Low": "#2ecc71", "Medium": "#f39c12", "High": "#e74c3c"}

    # Class distribution
    fig, ax = plt.subplots(figsize=(6, 4))
    order = ["Low", "Medium", "High"]
    counts = df["burnout_risk"].value_counts().reindex(order)
    ax.bar(counts.index, counts.values,
           color=[palette[c] for c in order], edgecolor="white", width=0.5)
    ax.set_title("Burnout Risk Distribution", fontsize=14, fontweight="bold")
    ax.set_xlabel("Risk Level"); ax.set_ylabel("Count")
    for i, v in enumerate(counts.values):
        ax.text(i, v + 8, str(v), ha="center", fontsize=11)
    plt.tight_layout(); plt.savefig(f"{out_dir}/class_distribution.png", dpi=150); plt.close()

    # Feature correlation heatmap
    fig, ax = plt.subplots(figsize=(10, 8))
    corr = df[feature_cols].corr()
    mask = np.triu(np.ones_like(corr, dtype=bool))
    sns.heatmap(corr, mask=mask, annot=True, fmt=".2f", cmap="coolwarm",
                center=0, ax=ax, linewidths=0.5, cbar_kws={"shrink": 0.8})
    ax.set_title("Feature Correlation Matrix", fontsize=14, fontweight="bold")
    plt.tight_layout(); plt.savefig(f"{out_dir}/correlation_heatmap.png", dpi=150); plt.close()

    # Box plots: key features vs burnout risk
    key_features = ["sleep_hours", "study_hours", "stress_level", "mood_score",
                    "exercise_minutes", "screen_time_hours"]
    fig, axes = plt.subplots(2, 3, figsize=(14, 8))
    for ax, feat in zip(axes.flat, key_features):
        df.boxplot(column=feat, by="burnout_risk", ax=ax,
                   positions=[0, 1, 2], labels=order,
                   boxprops=dict(color="steelblue"),
                   medianprops=dict(color="red", linewidth=2))
        ax.set_title(feat.replace("_", " ").title(), fontsize=11)
        ax.set_xlabel(""); ax.set_ylabel("")
    plt.suptitle("Feature Distributions by Burnout Risk", fontsize=13, fontweight="bold", y=1.01)
    plt.tight_layout(); plt.savefig(f"{out_dir}/feature_boxplots.png", dpi=150); plt.close()

    print(f"  [EDA] Plots saved → {out_dir}/")


# ──────────────────────────────────────────────────────────────────────────────
# 3.  MODEL TRAINING & EVALUATION
# ──────────────────────────────────────────────────────────────────────────────

MODELS = {
    "Logistic Regression":    LogisticRegression(max_iter=500, random_state=42),
    "K-Nearest Neighbors":    KNeighborsClassifier(n_neighbors=7),
    "Support Vector Machine": SVC(kernel="rbf", probability=True, random_state=42),
    "Random Forest":          RandomForestClassifier(n_estimators=150, max_depth=10,
                                                     random_state=42, n_jobs=-1),
    "Gradient Boosting":      GradientBoostingClassifier(n_estimators=150, learning_rate=0.1,
                                                          max_depth=4, random_state=42),
}

CLASS_ORDER = ["Low", "Medium", "High"]


def build_pipelines(models: dict) -> dict:
    return {
        name: Pipeline([("scaler", StandardScaler()), ("clf", model)])
        for name, model in models.items()
    }


def evaluate_models(
    pipelines: dict,
    X_train, X_test, y_train, y_test,
    label_encoder: LabelEncoder,
    out_dir: str = "plots",
) -> pd.DataFrame:
    results = []
    os.makedirs(out_dir, exist_ok=True)

    for name, pipe in pipelines.items():
        pipe.fit(X_train, y_train)
        y_pred = pipe.predict(X_test)

        # Cross-validation accuracy
        cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        cv_scores = cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy")

        acc = accuracy_score(y_test, y_pred)
        try:
            y_prob = pipe.predict_proba(X_test)
            auc = roc_auc_score(
                label_encoder.transform(y_test),
                y_prob,
                multi_class="ovr", average="weighted"
            )
        except Exception:
            auc = float("nan")

        results.append({
            "Model":       name,
            "Test Acc":    round(acc, 4),
            "CV Mean":     round(cv_scores.mean(), 4),
            "CV Std":      round(cv_scores.std(), 4),
            "AUC (OvR)":   round(auc, 4),
        })
        print(f"  {name:<28}  Acc={acc:.3f}  CV={cv_scores.mean():.3f}±{cv_scores.std():.3f}  AUC={auc:.3f}")

    return pd.DataFrame(results).sort_values("Test Acc", ascending=False)


def plot_confusion_matrix(pipe, X_test, y_test, name: str, out_dir: str = "plots") -> None:
    y_pred = pipe.predict(X_test)
    cm = confusion_matrix(y_test, y_pred, labels=CLASS_ORDER)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=CLASS_ORDER)
    fig, ax = plt.subplots(figsize=(6, 5))
    disp.plot(ax=ax, cmap="Blues", colorbar=False)
    ax.set_title(f"Confusion Matrix — {name}", fontsize=12, fontweight="bold")
    safe = name.lower().replace(" ", "_")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/cm_{safe}.png", dpi=150)
    plt.close()


def plot_feature_importance(pipe, feature_names: list, name: str, out_dir: str = "plots") -> None:
    clf = pipe.named_steps["clf"]
    if not hasattr(clf, "feature_importances_"):
        return
    importances = clf.feature_importances_
    idx = np.argsort(importances)[::-1]
    fig, ax = plt.subplots(figsize=(9, 5))
    colors = plt.cm.RdYlGn_r(np.linspace(0.1, 0.9, len(feature_names)))
    ax.bar(range(len(feature_names)), importances[idx], color=colors[idx], edgecolor="white")
    ax.set_xticks(range(len(feature_names)))
    ax.set_xticklabels([feature_names[i] for i in idx], rotation=35, ha="right", fontsize=9)
    ax.set_title(f"Feature Importances — {name}", fontsize=13, fontweight="bold")
    ax.set_ylabel("Importance Score")
    plt.tight_layout()
    safe = name.lower().replace(" ", "_")
    plt.savefig(f"{out_dir}/feature_importance_{safe}.png", dpi=150)
    plt.close()


def plot_model_comparison(results_df: pd.DataFrame, out_dir: str = "plots") -> None:
    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(results_df))
    bars = ax.bar(x, results_df["Test Acc"], width=0.5,
                  color=plt.cm.tab10(np.linspace(0, 1, len(results_df))),
                  edgecolor="white")
    ax.errorbar(x, results_df["CV Mean"], yerr=results_df["CV Std"],
                fmt="none", ecolor="black", capsize=5, linewidth=1.5, label="CV ± Std")
    ax.set_xticks(x)
    ax.set_xticklabels(results_df["Model"], rotation=20, ha="right")
    ax.set_ylim(0.5, 1.0)
    ax.set_ylabel("Accuracy")
    ax.set_title("Model Comparison — Test Accuracy vs CV Score", fontsize=13, fontweight="bold")
    ax.legend()
    for bar, val in zip(bars, results_df["Test Acc"]):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                f"{val:.3f}", ha="center", va="bottom", fontsize=9, fontweight="bold")
    plt.tight_layout()
    plt.savefig(f"{out_dir}/model_comparison.png", dpi=150)
    plt.close()


# ──────────────────────────────────────────────────────────────────────────────
# 4.  MAIN PIPELINE
# ──────────────────────────────────────────────────────────────────────────────

def main():
    print("\n" + "═" * 60)
    print("  Student Wellness & Burnout Risk Classifier")
    print("  BYOP  |  AI & ML  |  VIT Bhopal University")
    print("═" * 60)

    # ── Step 1: Data ──
    print("\n[1/5] Generating synthetic dataset …")
    df = generate_dataset(n_samples=1200)
    df.to_csv("burnout_dataset.csv", index=False)
    print(f"       Samples: {len(df)}  |  Class balance:\n{df['burnout_risk'].value_counts().to_string()}")

    # ── Step 2: EDA ──
    print("\n[2/5] Running Exploratory Data Analysis …")
    run_eda(df)

    # ── Step 3: Preprocessing ──
    print("\n[3/5] Preprocessing …")
    feature_cols = [c for c in df.columns if c != "burnout_risk"]
    le = LabelEncoder()
    le.fit(CLASS_ORDER)

    X = df[feature_cols].values
    y = df["burnout_risk"].values

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, stratify=y, random_state=42
    )
    print(f"       Train={len(X_train)}  Test={len(X_test)}")

    # ── Step 4: Train & Evaluate ──
    print("\n[4/5] Training & evaluating models …")
    pipelines = build_pipelines(MODELS)
    results_df = evaluate_models(pipelines, X_train, X_test, y_train, y_test, le)

    print("\n  ─── Leaderboard ───")
    print(results_df.to_string(index=False))

    # Plots
    plot_model_comparison(results_df)
    best_name = results_df.iloc[0]["Model"]
    best_pipe = pipelines[best_name]
    print(f"\n  Best model: {best_name}")

    print("\n[5/5] Generating diagnostic plots …")
    plot_confusion_matrix(best_pipe, X_test, y_test, best_name)
    plot_feature_importance(best_pipe, feature_cols, best_name)

    # Detailed classification report
    y_pred = best_pipe.predict(X_test)
    print(f"\n  Classification Report ({best_name}):")
    print(classification_report(y_test, y_pred, target_names=CLASS_ORDER))

    # ── Save artefacts ──
    os.makedirs("model", exist_ok=True)
    joblib.dump(best_pipe, "model/burnout_model.pkl")
    joblib.dump(feature_cols, "model/feature_names.pkl")
    joblib.dump(CLASS_ORDER, "model/class_order.pkl")
    print("\n  Saved → model/burnout_model.pkl")
    print("  Saved → model/feature_names.pkl")
    print("  All plots   → plots/")
    print("\n" + "═" * 60)
    print("  Training complete. Run predict.py to test inference.")
    print("═" * 60 + "\n")


if __name__ == "__main__":
    main()
