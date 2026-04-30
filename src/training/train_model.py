import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# ---------- LOAD DATA ----------
df = pd.read_csv("data/dataset/training_data.csv")

print("Dataset size:", len(df))

# ---------- FEATURES ----------
X = df[[
    "resume_length",
    "job_length",
    "word_overlap",
    "length_ratio",
    "overlap_ratio"
]]
y = df["label"]

# ---------- SPLIT RATIOS ----------
splits = {
    "80-20": 0.2,
    "75-25": 0.25,
    "70-30": 0.3
}

results = []

# =========================================================
# 🔁 LOOP THROUGH SPLITS
# =========================================================
for name, test_size in splits.items():
    print(f"\n==============================")
    print(f"🔹 Split: {name}")
    print(f"==============================")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )

    # ---------- Logistic Regression ----------
    lr = Pipeline([
        ("scaler", StandardScaler()),
        ("model", LogisticRegression(class_weight="balanced", max_iter=500))
    ])

    lr.fit(X_train, y_train)
    y_pred_lr = lr.predict(X_test)

    # ---------- Random Forest ----------
    rf = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=42
    )

    rf.fit(X_train, y_train)

    y_probs = rf.predict_proba(X_test)[:, 1]
    y_pred_rf = (y_probs > 0.55).astype(int)

    # ---------- ENSEMBLE ----------
    y_pred_ensemble = ((y_pred_lr + y_pred_rf) > 0).astype(int)

    # ---------- METRICS ----------
    def get_metrics(y_true, y_pred, model_name):
        report = classification_report(y_true, y_pred, output_dict=True)
        return {
            "split": name,
            "model": model_name,
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": report["1"]["precision"],
            "recall": report["1"]["recall"],
            "f1": report["1"]["f1-score"]
        }

    results.append(get_metrics(y_test, y_pred_lr, "Logistic"))
    results.append(get_metrics(y_test, y_pred_rf, "RandomForest"))
    results.append(get_metrics(y_test, y_pred_ensemble, "Ensemble"))

# ---------- RESULTS TABLE ----------
results_df = pd.DataFrame(results)

print("\n\n📊 FINAL COMPARISON TABLE:")
print(results_df)

results_df.to_csv("data/dataset/model_comparison.csv", index=False)