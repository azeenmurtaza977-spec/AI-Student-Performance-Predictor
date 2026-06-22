import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns
import os

os.makedirs("static/charts", exist_ok=True)

df = pd.read_csv("StudentPerformanceFactors.csv")

numeric_cols = [
    "Hours_Studied", "Attendance", "Sleep_Hours",
    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity", "Exam_Score"
]
numeric_df = df[numeric_cols]

sns.set_theme(style="whitegrid", font_scale=1.05)
ACCENT  = "#6366f1"
ACCENT2 = "#06b6d4"

# ── 1. Attendance Distribution ──────────────────────────────
plt.figure(figsize=(9, 5.5))
sns.histplot(df["Attendance"], bins=10, color=ACCENT,
             edgecolor="white", alpha=0.85, kde=True,
             line_kws={"linewidth": 2.5})
plt.axvline(df["Attendance"].mean(), color="#ef4444", linestyle="--",
            linewidth=2, label=f"Mean = {df['Attendance'].mean():.1f}%")
plt.title("Attendance Distribution", fontsize=16, fontweight="bold", pad=12)
plt.xlabel("Attendance (%)")
plt.ylabel("Number of Students")
plt.legend()
sns.despine()
plt.tight_layout()
plt.savefig("static/charts/attendance_dist.png", dpi=150)
plt.close()
print("✅ attendance_dist.png")

# ── 2. Marks (Exam Score) Distribution ──────────────────────
plt.figure(figsize=(9, 5.5))
sns.histplot(df["Exam_Score"], bins=12, color=ACCENT2,
             edgecolor="white", alpha=0.85, kde=True,
             line_kws={"linewidth": 2.5})
plt.axvline(df["Exam_Score"].mean(), color="#ef4444", linestyle="--",
            linewidth=2, label=f"Mean = {df['Exam_Score'].mean():.1f}")
plt.axvline(df["Exam_Score"].median(), color="#16a34a", linestyle="--",
            linewidth=2, label=f"Median = {df['Exam_Score'].median():.1f}")
plt.title("Marks (Exam Score) Distribution", fontsize=16, fontweight="bold", pad=12)
plt.xlabel("Exam Score")
plt.ylabel("Number of Students")
plt.legend()
sns.despine()
plt.tight_layout()
plt.savefig("static/charts/marks_dist.png", dpi=150)
plt.close()
print("✅ marks_dist.png")

# ── 3. Feature Correlation Heatmap ──────────────────────────
plt.figure(figsize=(9, 7))
corr = numeric_df.corr()
mask = np.triu(np.ones_like(corr, dtype=bool))
sns.heatmap(corr, mask=mask, annot=True, fmt=".2f",
            cmap="coolwarm", center=0, square=True,
            linewidths=0.6, cbar_kws={"shrink": 0.8},
            annot_kws={"size": 11})
plt.title("Feature Correlation Heatmap", fontsize=16, fontweight="bold", pad=15)
plt.xticks(rotation=40, ha="right")
plt.tight_layout()
plt.savefig("static/charts/heatmap.png", dpi=150, bbox_inches="tight")
plt.close()
print("✅ heatmap.png")

# ── 4. Performance Categories ────────────────────────────────
def get_category(score):
    if score >= 85: return "Excellent"
    elif score >= 70: return "Good"
    elif score >= 55: return "Average"
    else: return "Needs Improvement"

df["Category"] = df["Exam_Score"].apply(get_category)
cat_counts = df["Category"].value_counts()
order  = ["Excellent", "Good", "Average", "Needs Improvement"]
colors = ["#10b981", "#6366f1", "#f59e0b", "#ef4444"]
counts = [cat_counts.get(c, 0) for c in order]

plt.figure(figsize=(9, 5.5))
bars = plt.bar(order, counts, color=colors, edgecolor="white", width=0.55)
for bar, count in zip(bars, counts):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 30,
             str(count), ha="center", va="bottom", fontweight="bold", fontsize=12)
plt.title("Student Performance Categories", fontsize=16, fontweight="bold", pad=12)
plt.xlabel("Category")
plt.ylabel("Number of Students")
sns.despine()
plt.tight_layout()
plt.savefig("static/charts/performance_categories.png", dpi=150)
plt.close()
print("✅ performance_categories.png")

print("\n✅ All charts saved to static/charts/")