import pandas as pd
import shap
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier

# ---------- LOAD DATA ----------
df = pd.read_csv("data/dataset/training_data.csv")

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

# ---------- TRAIN MODEL ----------
model = RandomForestClassifier(n_estimators=100, random_state=42)
model.fit(X_train, y_train)

# ---------- SHAP EXPLAINER ----------
explainer = shap.Explainer(model, X_train)

X_sample = X_test.iloc[:50]

shap_values = explainer(X_sample)

# 🔥 FIX: Select class 1 (positive class)
shap_values_class1 = shap_values[:, :, 1]

# ---------- GLOBAL IMPORTANCE ----------
print("\nGenerating SHAP summary plot...")
shap.plots.beeswarm(shap_values_class1)

# ---------- LOCAL EXPLANATION ----------
print("\nGenerating local explanation...")
shap.plots.waterfall(shap_values_class1[0])