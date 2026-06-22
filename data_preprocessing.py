import pandas as pd
import matplotlib
matplotlib.use("Agg")  # saves images without needing a display
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
import os

# =========================
# 1. LOAD DATASET
# =========================
df = pd.read_csv("StudentPerformanceFactors.csv")
print("=== STEP 1: LOAD DATA ===")
print(f"Initial shape: {df.shape}\n")

# =========================
# 2. HANDLE MISSING VALUES
# =========================
print("=== STEP 2: MISSING VALUE HANDLING ===")
print(f"Missing values before cleaning:\n{df.isnull().sum()}\n")

for col in df.columns:
    if df[col].isnull().sum() > 0:
        if pd.api.types.is_numeric_dtype(df[col]):
            df[col] = df[col].fillna(df[col].median())
        else:
            df[col] = df[col].fillna(df[col].mode()[0])

print(f"Missing values after cleaning:\n{df.isnull().sum()}\n")

# =========================
# 3. REMOVE DUPLICATES
# =========================
print("=== STEP 3: DUPLICATE REMOVAL ===")
duplicates_count = df.duplicated().sum()
print(f"Duplicate rows found: {duplicates_count}")
df = df.drop_duplicates()
print(f"Shape after removing duplicates: {df.shape}\n")

# =========================
# 4. FEATURE SELECTION
# =========================
print("=== STEP 4: FEATURE SELECTION ===")
selected_features = [
    "Hours_Studied",
    "Attendance",
    "Sleep_Hours",
    "Previous_Scores",
    "Tutoring_Sessions",
    "Physical_Activity",
    "Motivation_Level",
    "Extracurricular_Activities",
    "Exam_Score"  # target, kept in the cleaned file
]
df = df[selected_features]
print(f"Selected features: {selected_features}")
print(f"Shape after feature selection: {df.shape}\n")


# =========================
# 5. DATA VISUALIZATION
# =========================
print("=== STEP 5: DATA VISUALIZATION ===")
os.makedirs("visuals", exist_ok=True)

sns.set_theme(style="whitegrid", font_scale=1.05)
ACCENT = "#4f46e5"
ACCENT2 = "#06b6d4"

numeric_df = df.select_dtypes(include=["int64", "float64"])

# 5a. Correlation heatmap (masked upper triangle, cleaner look)
import numpy as np
plt.figure(figsize=(8, 6.5))
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(
    corr, mask=mask, annot=True, fmt=".2f",
    cmap="coolwarm", center=0, square=True,
    linewidths=0.6, cbar_kws={"shrink": 0.8},
    annot_kws={"size": 10}
)
plt.title("Feature Correlation Heatmap", fontsize=15, fontweight="bold", pad=15)
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("visuals/correlation_heatmap.png", dpi=150)
plt.close()
print("Saved: visuals/correlation_heatmap.png")

# 5b. Distribution of Exam_Score with mean/median markers
plt.figure(figsize=(8, 5.5))
sns.histplot(df["Exam_Score"], kde=True, color=ACCENT, edgecolor="white", alpha=0.85)
mean_val = df["Exam_Score"].mean()
median_val = df["Exam_Score"].median()
plt.axvline(mean_val, color="#ef4444", linestyle="--", linewidth=1.8, label=f"Mean = {mean_val:.1f}")
plt.axvline(median_val, color="#16a34a", linestyle="--", linewidth=1.8, label=f"Median = {median_val:.1f}")
plt.title("Distribution of Exam Scores", fontsize=15, fontweight="bold", pad=12)
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")
plt.legend(frameon=True)
sns.despine()
plt.tight_layout()
plt.savefig("visuals/exam_score_distribution.png", dpi=150)
plt.close()
print("Saved: visuals/exam_score_distribution.png")

# 5c. Attendance vs Exam_Score with regression trend line
plt.figure(figsize=(8, 5.5))
sns.regplot(
    x="Attendance", y="Exam_Score", data=df,
    scatter_kws={"alpha": 0.25, "color": ACCENT2, "s": 25},
    line_kws={"color": "#ef4444", "linewidth": 2.5}
)
plt.title("Attendance vs Exam Score (with Trend Line)", fontsize=15, fontweight="bold", pad=12)
plt.xlabel("Attendance (%)")
plt.ylabel("Exam Score")
sns.despine()
plt.tight_layout()
plt.savefig("visuals/attendance_vs_examscore.png", dpi=150)
plt.close()
print("Saved: visuals/attendance_vs_examscore.png")

# 5d. Feature correlation with Exam Score (sorted bar chart)
plt.figure(figsize=(8, 5.5))
feature_corr = corr["Exam_Score"].drop("Exam_Score").sort_values(ascending=True)
colors = [ACCENT if v >= 0 else "#ef4444" for v in feature_corr.values]
plt.barh(feature_corr.index, feature_corr.values, color=colors, edgecolor="white")
plt.title("Feature Correlation with Exam Score", fontsize=15, fontweight="bold", pad=12)
plt.xlabel("Correlation Coefficient")
for i, v in enumerate(feature_corr.values):
    plt.text(v + (0.01 if v >= 0 else -0.04), i, f"{v:.2f}", va="center", fontsize=10)
sns.despine()
plt.tight_layout()
plt.savefig("visuals/feature_correlation_bar.png", dpi=150)
plt.close()
print("Saved: visuals/feature_correlation_bar.png\n")

# =========================
# 6. TRAIN-TEST SPLIT
# =========================
print("=== STEP 6: TRAIN-TEST SPLIT ===")
X = df.drop(columns=["Exam_Score"])
y = df["Exam_Score"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)
print(f"Training set size: {X_train.shape[0]} rows")
print(f"Testing set size: {X_test.shape[0]} rows\n")

# =========================
# 7. SAVE CLEANED DATASET
# =========================
df.to_csv("cleaned_data.csv", index=False)
print("=== DONE ===")
print("Cleaned dataset saved as cleaned_data.csv")