from flask import Flask, render_template, request
import pickle
import pandas as pd
import json
import os

app = Flask(__name__)

MODEL_PATH   = "models/student_model.pkl"
METRICS_PATH = "models/metrics.json"

# =========================
# LOAD MODEL + METRICS
# =========================
if not os.path.exists(MODEL_PATH):
    raise FileNotFoundError(
        "Model file not found. Please run 'python model.py' first to train and save the model."
    )

with open(MODEL_PATH, "rb") as f:
    model = pickle.load(f)

if os.path.exists(METRICS_PATH):
    with open(METRICS_PATH, "r") as f:
        raw_metrics = json.load(f)
else:
    raw_metrics = {"scores": {}, "best_model": "Unknown", "best_score": None}

# =========================
# ENRICH METRICS WITH MAE / MSE / ACCURACY
# If metrics.json already stores dicts with r2/mae/mse/accuracy, this is a no-op.
# If it stores plain floats (R² only), we wrap them so the template never crashes.
# =========================
enriched_scores = {}
for name, score in raw_metrics.get("scores", {}).items():
    if isinstance(score, dict):
        # Already a full dict — ensure all keys exist with fallback 0
        enriched_scores[name] = {
            "r2":       round(float(score.get("r2",       score.get("R2", 0))), 4),
            "mae":      round(float(score.get("mae",      score.get("MAE", 0))), 4),
            "mse":      round(float(score.get("mse",      score.get("MSE", 0))), 4),
            "accuracy": round(float(score.get("accuracy", score.get("r2", score.get("R2", 0))) * 100), 2),
        }
    else:
        # Plain float — treat it as R²; MAE/MSE unknown so set to None
        r2 = round(float(score), 4)
        enriched_scores[name] = {
            "r2":       r2,
            "mae":      None,   # update model.py to save these
            "mse":      None,
            "accuracy": round(r2 * 100, 2),
        }

metrics = {
    "scores":     enriched_scores,
    "best_model": raw_metrics.get("best_model", "Unknown"),
    "best_score": raw_metrics.get("best_score"),
}

# =========================
# CONSTANTS
# =========================
REQUIRED_NUMERIC = [
    "Hours_Studied", "Attendance", "Sleep_Hours",
    "Previous_Scores", "Tutoring_Sessions", "Physical_Activity"
]
REQUIRED_CATEGORICAL = ["Motivation_Level", "Extracurricular_Activities"]

VALID_RANGES = {
    "Hours_Studied":    (1,  44),
    "Attendance":       (60, 100),
    "Sleep_Hours":      (4,  10),
    "Previous_Scores":  (50, 100),
    "Tutoring_Sessions":(0,  8),
    "Physical_Activity":(0,  6),
}


# =========================
# RECOMMENDATIONS
# =========================
def generate_recommendations(values, prediction, level):
    tips = []
    strengths = []

    if values["Hours_Studied"] < 4:
        tips.append("Increase daily study time — you're below the 4–6 hour range linked to stronger scores.")
    else:
        strengths.append("Study Hours")

    if values["Attendance"] < 75:
        tips.append("Attendance is below 75% — consistent class attendance strongly correlates with better outcomes.")
    else:
        strengths.append("Attendance")

    if values["Sleep_Hours"] < 7:
        tips.append("You're getting less than 7 hours of sleep — aim for 7–8 hours to support memory and focus.")
    else:
        strengths.append("Sleep Habits")

    if values["Tutoring_Sessions"] < 2:
        tips.append("Consider attending more tutoring sessions — extra support sessions are linked to score improvement.")
    else:
        strengths.append("Tutoring Support")

    if values["Physical_Activity"] < 2:
        tips.append("Try adding light physical activity — regular movement is associated with better concentration.")
    else:
        strengths.append("Physical Activity")

    if values["Motivation_Level"] == "Low":
        tips.append("Low motivation indicated — breaking tasks into smaller daily goals can help build momentum.")
    else:
        strengths.append("Motivation Level")

    if values["Extracurricular_Activities"] == "No":
        tips.append("Engaging in extracurricular activities can support overall engagement and performance.")
    else:
        strengths.append("Engagement / Participation")

    if not tips:
        tips.append("All key factors look strong — keep maintaining this routine!")

    return tips, strengths


# =========================
# ROUTES
# =========================
@app.route("/")
def welcome():
    return render_template("welcome.html")


@app.route("/dashboard")
def dashboard():
    return render_template("dashboard.html", metrics=metrics)


@app.route("/predict", methods=["POST"])
def predict():
    # 1. Check required fields exist
    missing = [
        f for f in REQUIRED_NUMERIC + REQUIRED_CATEGORICAL
        if f not in request.form or request.form[f] == ""
    ]
    if missing:
        return render_template(
            "dashboard.html", metrics=metrics,
            error_message=f"Missing or empty field(s): {', '.join(missing)}. Please fill in the entire form."
        )

    # 2. Validate numeric type
    try:
        numeric_values = {field: float(request.form[field]) for field in REQUIRED_NUMERIC}
    except ValueError:
        return render_template(
            "dashboard.html", metrics=metrics,
            error_message="Please enter valid numbers for all numeric fields."
        )

    # 3. Validate numeric ranges
    range_errors = []
    for field, value in numeric_values.items():
        low, high = VALID_RANGES[field]
        if value < low or value > high:
            range_errors.append(
                f"{field.replace('_', ' ')} should be between {low} and {high} (you entered {int(value)})."
            )
    if range_errors:
        return render_template(
            "dashboard.html", metrics=metrics,
            error_message=" ".join(range_errors)
        )

    full_values = {
        **numeric_values,
        "Motivation_Level":          request.form["Motivation_Level"],
        "Extracurricular_Activities": request.form["Extracurricular_Activities"],
    }

    input_data = pd.DataFrame([full_values])[REQUIRED_NUMERIC + REQUIRED_CATEGORICAL]

    # 4. Run prediction
    try:
        prediction = round(float(model.predict(input_data)[0]), 2)
    except Exception:
        return render_template(
            "dashboard.html", metrics=metrics,
            error_message="Something went wrong while generating the prediction. Please check your inputs and try again."
        )

    prediction_clamped = max(0, min(100, prediction))

    if prediction >= 85:
       level = "Excellent"
    elif prediction >= 70:
         level = "Good"
    elif prediction >= 50:
        level = "Average"
    else:
       level = "Needs Improvement"

    tips, strengths = generate_recommendations(full_values, prediction, level)

    pie_good = round(prediction_clamped, 2)
    pie_bad  = round(100 - prediction_clamped, 2)

    return render_template(
        "dashboard.html",
        metrics=metrics,
        prediction=prediction,
        level=level,
        tips=tips,
        strengths=strengths,
        pie_good=pie_good,
        pie_bad=pie_bad
    )


@app.route("/evaluation")
def evaluation():
    return render_template("evaluation.html", metrics=metrics)
@app.route("/ui")
def ui():
    return render_template("ui.html")

@app.route("/insights")
def insights():
    df = pd.read_csv("StudentPerformanceFactors.csv")
    import numpy as np

    total_records  = len(df)
    avg_marks      = round(df["Exam_Score"].mean(), 1)
    avg_attendance = round(df["Attendance"].mean(), 1)

    att_hist, att_edges = np.histogram(df["Attendance"], bins=8)
    att_labels = [f"{int(att_edges[i])}–{int(att_edges[i+1])}" for i in range(len(att_hist))]

    sc_hist, sc_edges = np.histogram(df["Exam_Score"], bins=8)
    marks_labels = [f"{int(sc_edges[i])}–{int(sc_edges[i+1])}" for i in range(len(sc_hist))]

    def cat(s):
        if s>=85: return "Excellent"
        elif s>=70: return "Good"
        elif s>=55: return "Average"
        else: return "Needs Improvement"
    df["cat"] = df["Exam_Score"].apply(cat)
    cc = df["cat"].value_counts()
    cat_data = [int(cc.get(c,0)) for c in ["Excellent","Good","Average","Needs Improvement"]]

    return render_template("insights.html",
        metrics=metrics,
        total_records=total_records,
        avg_marks=avg_marks,
        avg_attendance=avg_attendance,
        att_labels=att_labels,
        att_data=att_hist.tolist(),
        marks_labels=marks_labels,
        marks_data=sc_hist.tolist(),
        cat_data=cat_data
    )

if __name__ == "__main__":
    app.run(debug=True)