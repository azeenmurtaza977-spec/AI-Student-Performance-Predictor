import os
import json
import pickle
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.metrics import r2_score, mean_absolute_error, mean_squared_error
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

df = pd.read_csv("StudentPerformanceFactors.csv")

numeric_cols     = ["Hours_Studied","Attendance","Sleep_Hours","Previous_Scores","Tutoring_Sessions","Physical_Activity"]
categorical_cols = ["Motivation_Level","Extracurricular_Activities"]
feature_cols     = numeric_cols + categorical_cols

df = df.dropna(subset=["Exam_Score"])
X = df[feature_cols]
y = df["Exam_Score"]

numeric_transformer     = Pipeline(steps=[("imputer", SimpleImputer(strategy="median"))])
categorical_transformer = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=False))
])
preprocessor = ColumnTransformer(transformers=[
    ("num", numeric_transformer, numeric_cols),
    ("cat", categorical_transformer, categorical_cols)
], remainder="passthrough")

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

candidates = {
    "RandomForest":      RandomForestRegressor(n_estimators=300, max_depth=10, min_samples_leaf=4, random_state=42, n_jobs=-1),
    "GradientBoosting":  GradientBoostingRegressor(n_estimators=150, learning_rate=0.05, max_depth=4, random_state=42)
}

scores      = {}
best_model  = None
best_score  = -float("inf")
best_name   = None

for name, reg in candidates.items():
    pipeline = Pipeline(steps=[("preprocessor", preprocessor), ("model", reg)])
    pipeline.fit(X_train, y_train)
    preds = pipeline.predict(X_test)

    r2       = round(float(r2_score(y_test, preds)), 4)
    mae      = round(float(mean_absolute_error(y_test, preds)), 4)
    mse      = round(float(mean_squared_error(y_test, preds)), 4)
    accuracy = round(r2 * 100, 2)   # expressed as a percentage of variance explained

    scores[name] = {"r2": r2, "mae": mae, "mse": mse, "accuracy": accuracy}
    print(f"{name} → R²: {r2}  MAE: {mae}  MSE: {mse}  Accuracy: {accuracy}%")

    if r2 > best_score:
        best_score = r2
        best_model = pipeline
        best_name  = name

print(f"\n✅ Best Model: {best_name}")

os.makedirs("models", exist_ok=True)

with open("models/student_model.pkl", "wb") as f:
    pickle.dump(best_model, f)

with open("models/metrics.json", "w") as f:
    json.dump({"scores": scores, "best_model": best_name, "best_score": best_score}, f, indent=2)

print("✅ Model saved  → models/student_model.pkl")
print("✅ Metrics saved → models/metrics.json")