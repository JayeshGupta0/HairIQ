# -*- coding: utf-8 -*-
"""
train_compare.py — Female Haircut Recommendation System
Steps: Preprocess → Train 3 Models → Evaluate → Compare → Tune → Collab Filter → Save
"""

import os
import time
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")          # non-interactive backend for saving figures
import matplotlib.pyplot as plt
import seaborn as sns
import joblib

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

warnings.filterwarnings("ignore")

# ─────────────────────────────────────────────────────────────
# PATHS
# ─────────────────────────────────────────────────────────────
os.makedirs("model", exist_ok=True)
os.makedirs("plots", exist_ok=True)

FEATURES = ["face_shape", "hair_type", "hair_length", "age_group", "hair_volume"]
TARGET   = "hairstyle"

# ─────────────────────────────────────────────────────────────
# STEP 1 — LOAD & PREPROCESS
# ─────────────────────────────────────────────────────────────
print("=" * 65)
print("STEP 1 — DATA PREPROCESSING")
print("=" * 65)

df = pd.read_csv("data/dataset.csv")
print(f"Loaded dataset: {df.shape[0]} rows × {df.shape[1]} cols")

print("\nClass distribution (full dataset):")
dist = df[TARGET].value_counts()
print(dist.to_string())

# Encode features
encoders = {}
df_enc = df.copy()
for col in FEATURES + [TARGET]:
    le = LabelEncoder()
    df_enc[col] = le.fit_transform(df[col])
    encoders[col] = le

X = df_enc[FEATURES].values
y = df_enc[TARGET].values

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

print(f"\nTrain size: {len(X_train)} | Test size: {len(X_test)}")
print("\nClass distribution — TRAIN split:")
train_dist = pd.Series(y_train).map(
    dict(enumerate(encoders[TARGET].classes_))
).value_counts()
print(train_dist.to_string())

# ─────────────────────────────────────────────────────────────
# STEP 2 & 3 — TRAIN & EVALUATE ALL 3 MODELS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 2 & 3 — TRAINING & EVALUATION")
print("=" * 65)

results = {}

def evaluate_model(name, model, X_tr, y_tr, X_te, y_te):
    """Train, time, evaluate a model. Returns metrics dict."""
    print(f"\n{'='*55}")
    print(f"  MODEL: {name}")
    print(f"{'='*55}")

    # Training time
    t0 = time.time()
    model.fit(X_tr, y_tr)
    train_time = time.time() - t0

    # Prediction time (single sample)
    sample = X_te[0:1]
    t1 = time.time()
    for _ in range(100):
        model.predict(sample)
    pred_time = (time.time() - t1) / 100   # avg over 100 calls

    y_pred = model.predict(X_te)
    acc    = accuracy_score(y_te, y_pred)

    print(f"  Test Accuracy  : {acc:.4f}")
    print(f"  Train Time     : {train_time:.3f}s")
    print(f"  Predict Time   : {pred_time*1000:.3f}ms")

    print("\n  Classification Report:")
    class_names = encoders[TARGET].classes_
    print(classification_report(y_te, y_pred, target_names=class_names))

    # Cross-validation
    cv_scores = cross_val_score(model, X, y, cv=5, scoring="accuracy", n_jobs=-1)
    cv_mean   = cv_scores.mean()
    cv_std    = cv_scores.std()
    print(f"  5-Fold CV Accuracy: {cv_mean:.4f} ± {cv_std:.4f}")

    # Confusion Matrix
    cm = confusion_matrix(y_te, y_pred)
    plt.figure(figsize=(12, 9))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=class_names, yticklabels=class_names,
        linewidths=0.5
    )
    plt.title(f"Confusion Matrix — {name}", fontsize=14, fontweight="bold")
    plt.ylabel("True Label", fontsize=11)
    plt.xlabel("Predicted Label", fontsize=11)
    plt.xticks(rotation=45, ha="right")
    plt.tight_layout()
    safe_name = name.replace(" ", "_").replace("(", "").replace(")", "")
    plt.savefig(f"plots/cm_{safe_name}.png", dpi=120)
    plt.close()
    print(f"  Confusion matrix saved → plots/cm_{safe_name}.png")

    return {
        "model"       : model,
        "acc"         : acc,
        "cv"          : cv_mean,
        "cv_std"      : cv_std,
        "train_time"  : train_time,
        "pred_time_ms": pred_time * 1000,
        "y_pred"      : y_pred,
    }


# ── Random Forest ────────────────────────────────────────────
rf_model = RandomForestClassifier(
    n_estimators=200,
    max_depth=None,
    min_samples_split=2,
    random_state=42,
    class_weight="balanced",
    n_jobs=-1,
)
results["Random Forest"] = evaluate_model(
    "Random Forest", rf_model, X_train, y_train, X_test, y_test
)

# ── KNN ──────────────────────────────────────────────────────
knn_model = KNeighborsClassifier(
    n_neighbors=7,
    metric="hamming",
    weights="distance",
    n_jobs=-1,
)
results["KNN (Hamming)"] = evaluate_model(
    "KNN (Hamming)", knn_model, X_train, y_train, X_test, y_test
)

# ── LightGBM / fallback GBM ──────────────────────────────────
try:
    import lightgbm as lgb
    lgbm_model = lgb.LGBMClassifier(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        num_leaves=31,
        class_weight="balanced",
        random_state=42,
        verbose=-1,
    )
    model_name = "LightGBM"
except ImportError:
    from sklearn.ensemble import GradientBoostingClassifier
    lgbm_model = GradientBoostingClassifier(
        n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42
    )
    model_name = "GradientBoosting (sklearn)"

results[model_name] = evaluate_model(
    model_name, lgbm_model, X_train, y_train, X_test, y_test
)

# ─────────────────────────────────────────────────────────────
# STEP 4 — COMPARISON TABLE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 4 — MODEL COMPARISON TABLE")
print("=" * 65)

header = f"{'Model':<22} {'CV Acc':>9} {'Test Acc':>10} {'Train(s)':>10} {'Pred(ms)':>10}"
sep    = "-" * 65
print(sep)
print(header)
print(sep)
for name, r in results.items():
    row = (
        f"{name:<22} "
        f"{r['cv']:.4f}   "
        f"{r['acc']:.4f}     "
        f"{r['train_time']:>6.2f}s   "
        f"{r['pred_time_ms']:>6.3f}ms"
    )
    print(row)
print(sep)

# ─────────────────────────────────────────────────────────────
# STEP 5 — FEATURE IMPORTANCE
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 5 — FEATURE IMPORTANCE")
print("=" * 65)

def plot_feature_importance(name, model, feature_names):
    try:
        importances = model.feature_importances_
        idx = np.argsort(importances)[::-1]
        plt.figure(figsize=(8, 5))
        colors = ["#4f46e5", "#7c3aed", "#a855f7", "#ec4899", "#f97316"]
        plt.bar(
            [feature_names[i] for i in idx],
            importances[idx],
            color=colors,
            edgecolor="white",
            linewidth=0.5,
        )
        plt.title(f"Feature Importance — {name}", fontsize=13, fontweight="bold")
        plt.ylabel("Importance Score")
        plt.xlabel("Feature")
        plt.xticks(rotation=15)
        plt.tight_layout()
        safe = name.replace(" ", "_").replace("(", "").replace(")", "")
        plt.savefig(f"plots/fi_{safe}.png", dpi=120)
        plt.close()
        print(f"  Feature importances saved → plots/fi_{safe}.png")
        for i in idx:
            print(f"    {feature_names[i]:<15} : {importances[i]:.4f}")
    except AttributeError:
        print(f"  {name} does not expose feature_importances_")

plot_feature_importance("Random Forest", results["Random Forest"]["model"], FEATURES)
plot_feature_importance(model_name, results[model_name]["model"], FEATURES)

# ─────────────────────────────────────────────────────────────
# IDENTIFY BEST MODEL
# ─────────────────────────────────────────────────────────────
best_name = max(results, key=lambda k: results[k]["cv"])
print(f"\n[BEST] Best model (highest CV accuracy): {best_name}")
best_model = results[best_name]["model"]

# ─────────────────────────────────────────────────────────────
# STEP 6 — HYPERPARAMETER TUNING (best model)
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print(f"STEP 6 — HYPERPARAMETER TUNING  [{best_name}]")
print("=" * 65)

if "Random Forest" in best_name:
    param_dist = {
        "n_estimators"    : [100, 200, 300],
        "max_depth"       : [None, 10, 20],
        "min_samples_split": [2, 5, 10],
    }
    base = RandomForestClassifier(
        class_weight="balanced", random_state=42, n_jobs=-1
    )
elif "LightGBM" in best_name or "LGBM" in best_name:
    param_dist = {
        "n_estimators" : [200, 300, 500],
        "learning_rate": [0.01, 0.05, 0.1],
        "num_leaves"   : [15, 31, 63],
    }
    base = lgb.LGBMClassifier(
        class_weight="balanced", random_state=42, verbose=-1
    )
else:
    param_dist = None
    base       = None

if param_dist and base:
    search = RandomizedSearchCV(
        base,
        param_distributions=param_dist,
        n_iter=10,
        cv=5,
        scoring="accuracy",
        n_jobs=-1,
        random_state=42,
        verbose=0,
    )
    search.fit(X_train, y_train)
    print(f"  Best params : {search.best_params_}")
    print(f"  Best CV acc : {search.best_score_:.4f}")
    tuned_acc = accuracy_score(y_test, search.predict(X_test))
    print(f"  Tuned Test acc: {tuned_acc:.4f}")

    if tuned_acc > results[best_name]["acc"]:
        print(f"  [+] Tuned model is better - using as final model")
        best_model = search.best_estimator_
    else:
        print(f"  [=] Original model is equally good - keeping default")
else:
    print(f"  Skipping tuning for {best_name}")

# ─────────────────────────────────────────────────────────────
# STEP 7 — COLLABORATIVE FILTERING
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 7 — COLLABORATIVE FILTERING DEMO")
print("=" * 65)

def collaborative_recommend(user_input_dict, df_raw, enc_map, top_n=5):
    """
    Find top_n most similar profiles using Hamming distance.
    Returns most common hairstyle among them.
    """
    # Encode user input
    user_enc = []
    for feat in FEATURES:
        le    = enc_map[feat]
        val   = user_input_dict[feat]
        code  = le.transform([val])[0]
        user_enc.append(code)
    user_arr = np.array(user_enc, dtype=float)

    # Encode all dataset rows the same way
    ds_enc = df_raw.copy()
    for feat in FEATURES:
        ds_enc[feat] = enc_map[feat].transform(df_raw[feat])

    data_mat = ds_enc[FEATURES].values.astype(float)

    # Hamming distance (fraction of differing positions)
    dists = np.mean(data_mat != user_arr, axis=1)
    top_idx = np.argsort(dists)[:top_n]

    neighbour_styles = df_raw.iloc[top_idx][TARGET].values
    suggestion = pd.Series(neighbour_styles).mode()[0]
    return suggestion, list(neighbour_styles)


# Demo
sample_input = {
    "face_shape" : "Oval",
    "hair_type"  : "Curly",
    "hair_length": "Medium",
    "age_group"  : "Adult",
    "hair_volume": "High",
}

# ML prediction
sample_enc = np.array([
    encoders[feat].transform([sample_input[feat]])[0]
    for feat in FEATURES
]).reshape(1, -1)

ml_pred_enc   = best_model.predict(sample_enc)[0]
ml_pred_label = encoders[TARGET].inverse_transform([ml_pred_enc])[0]

if hasattr(best_model, "predict_proba"):
    proba      = best_model.predict_proba(sample_enc)[0]
    confidence = round(float(proba.max()), 4)
    top3_idx   = np.argsort(proba)[::-1][:3]
    top3       = list(encoders[TARGET].inverse_transform(top3_idx))
else:
    confidence = None
    top3       = [ml_pred_label]

collab_style, neighbours = collaborative_recommend(sample_input, df, encoders, top_n=5)

print(f"\n  Sample Input  : {sample_input}")
print(f"  ML Prediction : {ml_pred_label!r}  (confidence: {confidence})")
print(f"  Top-3 Preds   : {top3}")
print(f"  Collaborative  : {collab_style!r}  (from {neighbours})")

# ─────────────────────────────────────────────────────────────
# STEP 8 — SAVE MODEL & ENCODERS
# ─────────────────────────────────────────────────────────────
print("\n" + "=" * 65)
print("STEP 8 — SAVING MODEL")
print("=" * 65)

joblib.dump(best_model, "model/haircut_model.pkl")
joblib.dump(encoders,   "model/label_encoders.pkl")
joblib.dump(best_name,  "model/best_model_name.pkl")

print("  [OK] model/haircut_model.pkl    saved")
print("  [OK] model/label_encoders.pkl   saved")
print("  [OK] model/best_model_name.pkl  saved")
print("\n  Model saved. Ready for FastAPI integration.")
print("=" * 65)
