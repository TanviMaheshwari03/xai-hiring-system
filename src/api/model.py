import pandas as pd
import numpy as np
import joblib

# Load models
lr = joblib.load("models/logistic_model.pkl")
rf = joblib.load("models/random_forest_model.pkl")

# Load dataset
df = pd.read_csv("data/dataset/training_data.csv")


def prepare_features(row):
    return np.array([[
        row["resume_length"],
        row["job_length"],
        row["word_overlap"],
        row["length_ratio"],
        row["overlap_ratio"]
    ]])


def predict_score(row):
    try:
        features = pd.DataFrame([{
            "resume_length": row["resume_length"],
            "job_length": row["job_length"],
            "word_overlap": row["word_overlap"],
            "length_ratio": row["length_ratio"],
            "overlap_ratio": row["overlap_ratio"]
        }])

        # Logistic (pipeline handles scaling)
        lr_prob = lr.predict_proba(features)[0][1]

        # RF (works fine)
        rf_prob = rf.predict_proba(features)[0][1]

        score = (0.6 * lr_prob) + (0.4 * rf_prob)

        return float(score)

    except Exception as e:
        print("ERROR in prediction:", e)
        return 0.0


def get_ranked_candidates(n=20):
    df_copy = df.copy()

    # Predict score dynamically
    df_copy["predicted_score"] = df_copy.apply(predict_score, axis=1)

    # Sort
    df_sorted = df_copy.sort_values(by="predicted_score", ascending=False)

    return df_sorted.head(n).to_dict(orient="records")