import pandas as pd
import re

jobs = pd.read_csv("data/jobs/jobs_dataset.csv")

print("Columns found:", jobs.columns)

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"\s+", " ", text)
    return text

# Combine useful columns into one description
jobs["combined_text"] = (
    jobs["Title"].astype(str) + " " +
    jobs["Skills"].astype(str) + " " +
    jobs["Responsibilities"].astype(str) + " " +
    jobs["Keywords"].astype(str)
)

# Clean text
jobs["clean_description"] = jobs["combined_text"].apply(clean_text)

# Remove empty rows
jobs = jobs.dropna(subset=["clean_description"])

# Save
jobs.to_csv("data/jobs/jobs_cleaned.csv", index=False)

print("Jobs dataset cleaned:", len(jobs))