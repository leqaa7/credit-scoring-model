"""
=============================================================
  CREDIT SCORING MODEL — Full Machine Learning Pipeline
=============================================================
  Objective : Predict creditworthiness from financial history
  Algorithms : Logistic Regression, Decision Tree, Random Forest
  Metrics    : Accuracy, Precision, Recall, F1-Score, ROC-AUC
=============================================================
"""

import warnings
warnings.filterwarnings("ignore")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns

from sklearn.model_selection import train_test_split, StratifiedKFold, cross_val_score
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score,
    f1_score, roc_auc_score, roc_curve,
    confusion_matrix, classification_report,
    ConfusionMatrixDisplay
)
from sklearn.pipeline import Pipeline
from sklearn.inspection import permutation_importance
import os

SEED = 42
np.random.seed(SEED)
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)

# ─────────────────────────────────────────────
# 1. SYNTHETIC DATASET GENERATION
# ─────────────────────────────────────────────

def generate_dataset(n_samples: int = 5000) -> pd.DataFrame:
    """
    Generate a realistic synthetic credit dataset with engineered noise
    and class imbalance (~30 % default rate).
    """
    rng = np.random.default_rng(SEED)

    age                   = rng.integers(20, 70,  n_samples)
    annual_income         = rng.integers(20_000, 200_000, n_samples).astype(float)
    num_credit_lines      = rng.integers(1, 15,   n_samples)
    credit_utilization    = rng.uniform(0.01, 1.0, n_samples)
    num_late_payments     = rng.integers(0, 20,   n_samples)
    debt_to_income        = rng.uniform(0.05, 0.85, n_samples)
    employment_years      = rng.integers(0, 40,   n_samples)
    num_inquiries         = rng.integers(0, 10,   n_samples)
    loan_amount           = rng.integers(1_000, 80_000, n_samples).astype(float)
    existing_loans        = rng.integers(0, 5,    n_samples)
    savings_balance       = rng.integers(0, 100_000, n_samples).astype(float)
    payment_history_score = rng.integers(300, 850, n_samples)   # FICO-like score

    # Build credit score from features (ground-truth signal)
    credit_score = (
        0.30 * (payment_history_score / 850)
        - 0.20 * credit_utilization
        - 0.15 * (num_late_payments / 20)
        + 0.10 * (annual_income / 200_000)
        - 0.10 * debt_to_income
        + 0.08 * (employment_years / 40)
        - 0.07 * (num_inquiries / 10)
    ) + rng.normal(0, 0.05, n_samples)

    default = (credit_score < np.percentile(credit_score, 30)).astype(int)

    df = pd.DataFrame({
        "age":                   age,
        "annual_income":         annual_income,
        "num_credit_lines":      num_credit_lines,
        "credit_utilization":    credit_utilization.round(3),
        "num_late_payments":     num_late_payments,
        "debt_to_income":        debt_to_income.round(3),
        "employment_years":      employment_years,
        "num_inquiries":         num_inquiries,
        "loan_amount":           loan_amount,
        "existing_loans":        existing_loans,
        "savings_balance":       savings_balance,
        "payment_history_score": payment_history_score,
        "default":               default,
    })
    return df


# ─────────────────────────────────────────────
# 2. FEATURE ENGINEERING
# ─────────────────────────────────────────────

def feature_engineering(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()

    # Ratio features
    df["loan_to_income"]         = df["loan_amount"] / (df["annual_income"] + 1)
    df["savings_to_income"]      = df["savings_balance"] / (df["annual_income"] + 1)
    df["monthly_debt_burden"]    = (df["debt_to_income"] * df["annual_income"]) / 12
    df["late_payment_rate"]      = df["num_late_payments"] / (df["num_credit_lines"] + 1)

    # Binned age
    df["age_group"] = pd.cut(
        df["age"],
        bins=[18, 30, 45, 60, 100],
        labels=["Young", "Middle", "Senior", "Elder"]
    ).astype(str)

    # High-risk flags
    df["flag_high_utilization"]  = (df["credit_utilization"] > 0.75).astype(int)
    df["flag_recent_inquiries"]  = (df["num_inquiries"] >= 5).astype(int)
    df["flag_multiple_defaults"] = (df["num_late_payments"] >= 10).astype(int)

    # Encode categorical
    le = LabelEncoder()
    df["age_group_enc"] = le.fit_transform(df["age_group"])
    df.drop(columns=["age_group"], inplace=True)

    return df


# ─────────────────────────────────────────────
# 3. PREPROCESSING
# ─────────────────────────────────────────────

def preprocess(df: pd.DataFrame):
    X = df.drop(columns=["default"])
    y = df["default"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=SEED, stratify=y
    )
    scaler = StandardScaler()
    X_train_sc = scaler.fit_transform(X_train)
    X_test_sc  = scaler.transform(X_test)
    return X_train, X_test, X_train_sc, X_test_sc, y_train, y_test, scaler, X.columns.tolist()


# ─────────────────────────────────────────────
# 4. MODEL DEFINITIONS
# ─────────────────────────────────────────────

def get_models():
    return {
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=SEED, class_weight="balanced"),
        "Decision Tree":       DecisionTreeClassifier(max_depth=8, min_samples_leaf=20, random_state=SEED, class_weight="balanced"),
        "Random Forest":       RandomForestClassifier(n_estimators=200, max_depth=12, min_samples_leaf=10, random_state=SEED, class_weight="balanced", n_jobs=-1),
        "Gradient Boosting":   GradientBoostingClassifier(n_estimators=150, learning_rate=0.05, max_depth=5, random_state=SEED),
    }


# ─────────────────────────────────────────────
# 5. TRAINING & EVALUATION
# ─────────────────────────────────────────────

def evaluate_model(model, X_train, X_test, y_train, y_test, scaled=True):
    model.fit(X_train, y_train)
    y_pred  = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    results = {
        "accuracy":  accuracy_score(y_test, y_pred),
        "precision": precision_score(y_test, y_pred, zero_division=0),
        "recall":    recall_score(y_test, y_pred, zero_division=0),
        "f1":        f1_score(y_test, y_pred, zero_division=0),
        "roc_auc":   roc_auc_score(y_test, y_proba) if y_proba is not None else None,
        "y_pred":    y_pred,
        "y_proba":   y_proba,
    }
    return results


# ─────────────────────────────────────────────
# 6. VISUALISATIONS
# ─────────────────────────────────────────────

PALETTE = {
    "bg":      "#0d1117",
    "panel":   "#161b22",
    "border":  "#30363d",
    "accent1": "#58a6ff",
    "accent2": "#3fb950",
    "accent3": "#f78166",
    "accent4": "#d2a8ff",
    "text":    "#e6edf3",
    "subtext": "#8b949e",
}

MODEL_COLORS = ["#58a6ff", "#3fb950", "#f78166", "#d2a8ff"]

def apply_dark_style():
    plt.rcParams.update({
        "figure.facecolor":  PALETTE["bg"],
        "axes.facecolor":    PALETTE["panel"],
        "axes.edgecolor":    PALETTE["border"],
        "axes.labelcolor":   PALETTE["text"],
        "xtick.color":       PALETTE["subtext"],
        "ytick.color":       PALETTE["subtext"],
        "text.color":        PALETTE["text"],
        "grid.color":        PALETTE["border"],
        "grid.linewidth":    0.6,
        "legend.facecolor":  PALETTE["panel"],
        "legend.edgecolor":  PALETTE["border"],
        "font.family":       "monospace",
    })


def plot_eda(df: pd.DataFrame):
    apply_dark_style()
    fig, axes = plt.subplots(2, 3, figsize=(18, 10))
    fig.suptitle("Exploratory Data Analysis — Credit Dataset", fontsize=16,
                 color=PALETTE["text"], fontweight="bold", y=1.01)

    features = ["annual_income", "credit_utilization", "payment_history_score",
                "debt_to_income", "num_late_payments", "loan_amount"]
    colors   = [PALETTE["accent1"], PALETTE["accent2"], PALETTE["accent3"],
                PALETTE["accent4"], "#ffa657", "#79c0ff"]

    for ax, feat, col in zip(axes.flat, features, colors):
        for val, alpha in zip([0, 1], [0.5, 0.85]):
            ax.hist(df[df["default"] == val][feat], bins=40,
                    color=col, alpha=alpha, edgecolor="none", density=True,
                    label="Good" if val == 0 else "Default")
        ax.set_title(feat.replace("_", " ").title(), color=PALETTE["text"], fontsize=11)
        ax.set_xlabel("")
        ax.legend(fontsize=8)
        ax.grid(axis="y")

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/01_eda_distributions.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_correlation(df: pd.DataFrame):
    apply_dark_style()
    num_df = df.select_dtypes(include=np.number)
    corr   = num_df.corr()

    fig, ax = plt.subplots(figsize=(14, 11))
    mask = np.triu(np.ones_like(corr, dtype=bool))
    cmap = sns.diverging_palette(220, 10, as_cmap=True)
    sns.heatmap(corr, mask=mask, cmap=cmap, center=0,
                annot=True, fmt=".2f", annot_kws={"size": 7},
                linewidths=0.4, linecolor=PALETTE["border"], ax=ax,
                cbar_kws={"shrink": .7})
    ax.set_title("Feature Correlation Matrix", fontsize=15,
                 color=PALETTE["text"], fontweight="bold", pad=14)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/02_correlation_matrix.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_metrics_comparison(summary: pd.DataFrame):
    apply_dark_style()
    metrics = ["accuracy", "precision", "recall", "f1", "roc_auc"]
    x = np.arange(len(metrics))
    width = 0.18
    n = len(summary)

    fig, ax = plt.subplots(figsize=(14, 7))
    for i, (_, row) in enumerate(summary.iterrows()):
        offset = (i - n / 2 + 0.5) * width
        bars = ax.bar(x + offset, [row[m] for m in metrics],
                      width=width * 0.9, color=MODEL_COLORS[i],
                      label=row["model"], alpha=0.9, zorder=3)
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.005,
                    f"{h:.2f}", ha="center", va="bottom",
                    fontsize=7.5, color=PALETTE["text"])

    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", "\n").upper() for m in metrics], fontsize=10)
    ax.set_ylim(0, 1.12)
    ax.set_ylabel("Score", fontsize=12)
    ax.set_title("Model Performance Comparison — All Metrics", fontsize=14,
                 color=PALETTE["text"], fontweight="bold")
    ax.legend(loc="lower right", fontsize=10)
    ax.grid(axis="y", zorder=0)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/03_metrics_comparison.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_roc_curves(roc_data: dict, y_test):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(9, 7))
    ax.plot([0, 1], [0, 1], "--", color=PALETTE["subtext"], lw=1.2, label="Random Classifier")

    for (name, proba), col in zip(roc_data.items(), MODEL_COLORS):
        if proba is None:
            continue
        fpr, tpr, _ = roc_curve(y_test, proba)
        auc = roc_auc_score(y_test, proba)
        ax.plot(fpr, tpr, lw=2, color=col, label=f"{name} (AUC = {auc:.3f})")

    ax.fill_between([0, 1], [0, 1], alpha=0.04, color=PALETTE["subtext"])
    ax.set_xlabel("False Positive Rate", fontsize=12)
    ax.set_ylabel("True Positive Rate", fontsize=12)
    ax.set_title("ROC Curves — All Models", fontsize=14, fontweight="bold",
                 color=PALETTE["text"])
    ax.legend(fontsize=10, loc="lower right")
    ax.grid(True)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/04_roc_curves.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_confusion_matrices(conf_data: dict):
    apply_dark_style()
    n = len(conf_data)
    fig, axes = plt.subplots(1, n, figsize=(5 * n, 5))
    fig.suptitle("Confusion Matrices", fontsize=15, color=PALETTE["text"],
                 fontweight="bold")

    cmap = sns.light_palette(PALETTE["accent1"], as_cmap=True)
    for ax, (name, (cm, y_test, y_pred)) in zip(axes, conf_data.items()):
        disp = ConfusionMatrixDisplay(confusion_matrix=cm,
                                     display_labels=["Good Credit", "Default"])
        disp.plot(ax=ax, colorbar=False, cmap=cmap)
        ax.set_title(name, color=PALETTE["text"], fontsize=11, pad=8)
        ax.tick_params(colors=PALETTE["text"])
        for t in ax.texts:
            t.set_color(PALETTE["bg"])
            t.set_fontsize(13)
            t.set_fontweight("bold")
        ax.xaxis.label.set_color(PALETTE["text"])
        ax.yaxis.label.set_color(PALETTE["text"])
        ax.set_facecolor(PALETTE["panel"])

    plt.tight_layout()
    path = f"{OUTPUT_DIR}/05_confusion_matrices.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_feature_importance(model, feature_names: list, X_test, y_test):
    apply_dark_style()
    result = permutation_importance(model, X_test, y_test,
                                    n_repeats=15, random_state=SEED, n_jobs=-1)
    imp_mean = result.importances_mean
    imp_std  = result.importances_std
    order    = np.argsort(imp_mean)[::-1][:15]

    fig, ax = plt.subplots(figsize=(11, 7))
    colors_grad = plt.cm.Blues(np.linspace(0.4, 1.0, len(order)))[::-1]
    bars = ax.barh(
        [feature_names[i].replace("_", " ").title() for i in order[::-1]],
        imp_mean[order[::-1]],
        xerr=imp_std[order[::-1]],
        color=colors_grad[::-1],
        edgecolor=PALETTE["border"],
        capsize=4,
        zorder=3,
    )
    ax.set_xlabel("Mean Decrease in Accuracy (Permutation)", fontsize=11)
    ax.set_title("Top 15 Feature Importances — Random Forest",
                 fontsize=14, fontweight="bold", color=PALETTE["text"])
    ax.grid(axis="x", zorder=0)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/06_feature_importance.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


def plot_cross_val(cv_results: dict):
    apply_dark_style()
    fig, ax = plt.subplots(figsize=(10, 6))
    names   = list(cv_results.keys())
    means   = [v["mean"] for v in cv_results.values()]
    stds    = [v["std"]  for v in cv_results.values()]

    bars = ax.bar(names, means, yerr=stds, color=MODEL_COLORS[:len(names)],
                  capsize=8, width=0.5, alpha=0.88, zorder=3,
                  error_kw={"ecolor": PALETTE["text"], "lw": 2})
    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width() / 2,
                m + s + 0.003,
                f"{m:.3f} ± {s:.3f}",
                ha="center", fontsize=10, color=PALETTE["text"])

    ax.set_ylim(0.5, 1.05)
    ax.set_ylabel("ROC-AUC (5-Fold CV)", fontsize=12)
    ax.set_title("Cross-Validation ROC-AUC Scores", fontsize=14,
                 fontweight="bold", color=PALETTE["text"])
    ax.grid(axis="y", zorder=0)
    plt.tight_layout()
    path = f"{OUTPUT_DIR}/07_cross_validation.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor=PALETTE["bg"])
    plt.close(fig)
    print(f"  ✓  Saved {path}")


# ─────────────────────────────────────────────
# 7. REPORT
# ─────────────────────────────────────────────

def print_report(summary: pd.DataFrame, cv_results: dict):
    sep = "═" * 72
    print(f"\n{sep}")
    print("  CREDIT SCORING MODEL — RESULTS SUMMARY")
    print(sep)
    print(summary.to_string(index=False))
    print(f"\n{sep}")
    print("  5-FOLD CROSS-VALIDATION (ROC-AUC)")
    print(sep)
    for name, val in cv_results.items():
        print(f"  {name:<25}  {val['mean']:.4f}  ±  {val['std']:.4f}")
    print(f"{sep}\n")


def save_report(summary: pd.DataFrame, cv_results: dict):
    lines = []
    lines.append("CREDIT SCORING MODEL — FULL REPORT")
    lines.append("=" * 72)
    lines.append("")
    lines.append("PERFORMANCE METRICS")
    lines.append("-" * 72)
    lines.append(summary.to_string(index=False))
    lines.append("")
    lines.append("5-FOLD CROSS-VALIDATION (ROC-AUC)")
    lines.append("-" * 72)
    for name, val in cv_results.items():
        lines.append(f"{name:<25}  {val['mean']:.4f}  ±  {val['std']:.4f}")
    lines.append("")
    lines.append("CONCLUSION")
    lines.append("-" * 72)
    best = summary.sort_values("roc_auc", ascending=False).iloc[0]
    lines.append(f"Best model by ROC-AUC : {best['model']} ({best['roc_auc']:.4f})")
    lines.append(f"Best model by F1      : {summary.sort_values('f1', ascending=False).iloc[0]['model']}")
    lines.append("")
    path = f"{OUTPUT_DIR}/report.txt"
    with open(path, "w") as f:
        f.write("\n".join(lines))
    print(f"  ✓  Report saved → {path}")


# ─────────────────────────────────────────────
# 8. MAIN
# ─────────────────────────────────────────────

def main():
    print("\n━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━")
    print("  CREDIT SCORING ML PIPELINE")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    # 1. Data
    print("[1/7] Generating dataset …")
    df_raw = generate_dataset(5000)
    print(f"      Shape: {df_raw.shape}  |  Default rate: {df_raw['default'].mean():.1%}")

    # 2. EDA plots
    print("[2/7] Plotting EDA …")
    plot_eda(df_raw)
    plot_correlation(df_raw)

    # 3. Feature engineering
    print("[3/7] Feature engineering …")
    df = feature_engineering(df_raw)
    print(f"      Features after engineering: {df.shape[1] - 1}")

    # 4. Preprocessing
    print("[4/7] Preprocessing …")
    X_train, X_test, X_train_sc, X_test_sc, y_train, y_test, scaler, feat_names = preprocess(df)

    # 5. Train & evaluate
    print("[5/7] Training & evaluating models …")
    models      = get_models()
    results     = {}
    roc_data    = {}
    conf_data   = {}
    summary_rows = []

    scaled_models = {"Logistic Regression"}

    for name, model in models.items():
        Xtr = X_train_sc if name in scaled_models else X_train.values
        Xte = X_test_sc  if name in scaled_models else X_test.values

        res = evaluate_model(model, Xtr, Xte, y_train, y_test)
        results[name]   = res
        roc_data[name]  = res["y_proba"]
        cm = confusion_matrix(y_test, res["y_pred"])
        conf_data[name] = (cm, y_test, res["y_pred"])

        summary_rows.append({
            "model":     name,
            "accuracy":  round(res["accuracy"],  4),
            "precision": round(res["precision"], 4),
            "recall":    round(res["recall"],    4),
            "f1":        round(res["f1"],        4),
            "roc_auc":   round(res["roc_auc"],   4) if res["roc_auc"] else None,
        })
        print(f"      {name:<25} → AUC: {res['roc_auc']:.4f}  F1: {res['f1']:.4f}")

    summary = pd.DataFrame(summary_rows)
    summary.to_csv(f"{OUTPUT_DIR}/metrics_summary.csv", index=False)

    # 6. Cross-validation
    print("[6/7] Running 5-fold cross-validation …")
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)
    cv_results = {}
    for name, model in models.items():
        Xall = np.vstack([X_train_sc, X_test_sc]) if name in scaled_models \
               else np.vstack([X_train.values, X_test.values])
        yall = np.concatenate([y_train, y_test])
        scores = cross_val_score(model, Xall, yall, cv=cv,
                                 scoring="roc_auc", n_jobs=-1)
        cv_results[name] = {"mean": scores.mean(), "std": scores.std()}

    # 7. Remaining plots
    print("[7/7] Generating visualisations …")
    plot_metrics_comparison(summary)
    plot_roc_curves(roc_data, y_test)
    plot_confusion_matrices(conf_data)
    rf_model = models["Random Forest"]
    rf_model.fit(X_train.values, y_train)
    plot_feature_importance(rf_model, feat_names, X_test.values, y_test)
    plot_cross_val(cv_results)

    print_report(summary, cv_results)
    save_report(summary, cv_results)

    print("  All outputs written to ./outputs/")
    print("━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━\n")

    return summary, cv_results


if __name__ == "__main__":
    main()
