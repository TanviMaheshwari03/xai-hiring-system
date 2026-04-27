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
print(df.head())

# ---------- FEATURES ----------
X = df[[
    "resume_length",
    "job_length",
    "word_overlap",
    "length_ratio",
    "overlap_ratio"
]]
y = df["label"]

# ---------- SPLIT ----------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================================
# 🔹 MODEL 1: Logistic Regression (Scaled + Balanced)
# =========================================================
lr = Pipeline([
    ("scaler", StandardScaler()),
    ("model", LogisticRegression(class_weight="balanced", max_iter=500))
])

lr.fit(X_train, y_train)

y_pred_lr = lr.predict(X_test)
lr_probs = lr.predict_proba(X_test)[:, 1]

print("\n--- Logistic Regression ---")
print("Accuracy:", accuracy_score(y_test, y_pred_lr))
print(classification_report(y_test, y_pred_lr))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_lr))


# =========================================================
# 🔹 MODEL 2: Random Forest (with threshold tuning)
# =========================================================
rf = RandomForestClassifier(
    n_estimators=100,
    class_weight="balanced",
    random_state=42
)

rf.fit(X_train, y_train)

rf_probs = rf.predict_proba(X_test)[:, 1]

# 🔥 Tunable threshold
RF_THRESHOLD = 0.55
y_pred_rf = (rf_probs > RF_THRESHOLD).astype(int)

print("\n--- Random Forest ---")
print(f"Threshold used: {RF_THRESHOLD}")
print("Accuracy:", accuracy_score(y_test, y_pred_rf))
print(classification_report(y_test, y_pred_rf))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_rf))


# =========================================================
# 🔹 MODEL 3: WEIGHTED ENSEMBLE (FINAL)
# =========================================================

# 🔥 Combine probabilities (SMART ENSEMBLE)
# Logistic = recall heavy → weight more
# RF = precision heavy → weight less

combined_probs = (0.6 * lr_probs) + (0.4 * rf_probs)

# 🔥 Final threshold (tunable)
ENSEMBLE_THRESHOLD = 0.55
y_pred_ensemble = (combined_probs > ENSEMBLE_THRESHOLD).astype(int)

print("\n--- Weighted Ensemble Model ---")
print(f"Threshold used: {ENSEMBLE_THRESHOLD}")
print("Accuracy:", accuracy_score(y_test, y_pred_ensemble))
print(classification_report(y_test, y_pred_ensemble))
print("Confusion Matrix:")
print(confusion_matrix(y_test, y_pred_ensemble))


# =========================================================
# 🔹 INSIGHT SUMMARY
# =========================================================
print("\n--- MODEL INSIGHTS ---")
print("Logistic → High Recall (finds candidates)")
print("Random Forest → High Precision (filters candidates)")
print("Ensemble → Balanced Decision System")


import joblib

# Save models
joblib.dump(lr, "models/logistic_model.pkl")
joblib.dump(rf, "models/random_forest_model.pkl")

print("✅ Models saved in /models/")