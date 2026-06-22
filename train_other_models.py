import pandas as pd
import json

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import r2_score
from sklearn.preprocessing import OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

# =========================
# 1. LOAD CLEANED DATASET
# =========================
df = pd.read_csv("cleaned_data.csv")
print(f"Loaded cleaned dataset: {df.shape}\n")

numeric_cols = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity"
]
categorical_cols = [
    "Motivation_Level",
    "Extracurricular_Activities"
]

X = df[numeric_cols + categorical_cols]
y = df["Exam_Score"]

# =========================
# 2. PREPROCESSING
# =========================
preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore"), categorical_cols)
    ],
    remainder="passthrough"
)

# =========================
# 3. TRAIN-TEST SPLIT
# =========================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================
# 4. TRAIN MODELS (Option A)
# =========================
candidates = {
    "LinearRegression": LinearRegression(),
    "DecisionTreeRegressor": DecisionTreeRegressor(max_depth=5, random_state=42)
}

results = {}

print("=== MODEL TRAINING & ACCURACY===\n")

for name, reg in candidates.items():
    pipeline = Pipeline(steps=[
        ("preprocessor", preprocessor),
        ("model", reg)
    ])

    pipeline.fit(X_train, y_train)
    predictions = pipeline.predict(X_test)
    score = r2_score(y_test, predictions)
    results[name] = round(score, 3)

    print(f"{name} R² Score: {score:.3f}")

best_name = max(results, key=results.get)
print(f"\n✅ Best of Option A models: {best_name} (R² = {results[best_name]})")

# =========================
# 5. SAVE RESULTS
# =========================
with open("option_a_metrics.json", "w") as f:
    json.dump(results, f, indent=2)

print("\n✅ Results saved to option_a_metrics.json")