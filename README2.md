# 🎓 AI-Powered Student Performance Predictor

A Flask-based machine learning web application that predicts student exam scores based on key academic and behavioral factors. Built as part of the Softgrid Solutions internship program.

---

## 📌 Project Overview

This application uses supervised machine learning to predict a student's exam score from input features like study hours, attendance, sleep hours, and more. It provides personalized recommendations, model evaluation metrics, dataset visualizations, and an interactive UI — all served through a responsive Flask web app.

---

## 📂 Dataset Information

- **File:** `StudentPerformanceFactors.csv`
- **Records:** 6,607 students
- **Source:** Kaggle — Student Performance Factors dataset
- **Target Variable:** `Exam_Score` (0–100)

### Features Used

| Feature | Type | Description |
|---|---|---|
| Hours_Studied | Numeric | Daily study hours (1–44) |
| Attendance | Numeric | Attendance percentage (60–100) |
| Sleep_Hours | Numeric | Hours of sleep per night (4–10) |
| Previous_Scores | Numeric | Previous exam score (50–100) |
| Tutoring_Sessions | Numeric | Weekly tutoring sessions (0–8) |
| Physical_Activity | Numeric | Weekly physical activity hours (0–6) |
| Motivation_Level | Categorical | Low / Medium / High |
| Extracurricular_Activities | Categorical | Yes / No |

---

## 🤖 Model Used

Two models were trained and evaluated:

| Model | R² Score | MAE | MSE |
|---|---|---|---|
| Random Forest | ~0.624 | ~1.44 | ~6.13 |
| Gradient Boosting | ~0.625 | ~1.31 | ~5.38 |

- **Best Model:** Gradient Boosting Regressor (selected by highest R²)
- **Pipeline:** Scikit-learn Pipeline with `SimpleImputer` + `OneHotEncoder` + Regressor
- **Train/Test Split:** 80% / 20% with `random_state=42`

### Performance Categories
| Score | Category |
|---|---|
| ≥ 85 | Excellent |
| 70–84 | Good |
| 55–69 | Average |
| < 55 | Needs Improvement |

---

## ⚙️ Installation Steps

### 1. Clone or download the project

```bash
git clone <your-repo-url>
cd AI-Powered-Student-Performance-Predictor
```

### 2. Install dependencies

```bash
pip install flask scikit-learn pandas numpy matplotlib seaborn
```

### 3. Train the model

```bash
python model.py
```

This generates `models/student_model.pkl` and `models/metrics.json`.

### 4. Generate chart images

```bash
python generate_charts.py
```

This generates 4 chart images in `static/charts/`.

### 5. Run the app

```bash
python app.py
```

Open `http://127.0.0.1:5000` in your browser.

---

## 🗂️ Project Structure

```
AI-Powered-Student-Performance-Predictor/
│
├── app.py                        # Flask application
├── model.py                      # Model training & evaluation
├── data_preprocessing.py         # Data cleaning & visualization
├── generate_charts.py            # Generates dashboard chart images
│
├── StudentPerformanceFactors.csv # Raw dataset
├── cleaned_data.csv              # Cleaned dataset
│
├── models/
│   ├── student_model.pkl         # Trained model
│   └── metrics.json              # Evaluation metrics
│
├── static/
│   ├── style.css
│   └── charts/                   # Generated chart images
│       ├── heatmap.png
│       ├── attendance_dist.png
│       ├── marks_dist.png
│       └── performance_categories.png
│
├── templates/
│   ├── welcome.html              # Landing page
│   ├── dashboard.html            # Prediction + evaluation
│   ├── ui.html                   # Interactive slider UI (Day 4)
│   └── insights.html             # Dataset insights dashboard (Day 5)
│
└── README.md
```

---

## 🖥️ App Pages

| Route | Page | Description |
|---|---|---|
| `/` | Welcome | Landing page |
| `/dashboard` | Dashboard | Prediction form + model evaluation table |
| `/ui` | Predictor UI | Slider-based interactive grade predictor |
| `/insights` | Insights | Dataset analytics + 4 charts |

---

## 📸 Screenshots

> Add screenshots of each page after running the app:
> - Welcome page
> - Dashboard with prediction result
> - Insights dashboard with charts
> - Interactive UI page

---

## 🚀 Future Improvements

- Add user login and save prediction history per student
- Expand dataset with more diverse features (socioeconomic, geographic)
- Deploy to cloud (Render / Railway / AWS)
- Add SHAP explainability charts to show feature impact per prediction
- Support CSV upload for batch predictions
- Add email report generation for students

---

## 👩‍💻 Author

Built during the **Softgrid Solutions Software Development Internship**  
Stack: Python · Flask · Scikit-learn · Pandas · Matplotlib · Seaborn · Chart.js