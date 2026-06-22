# AI-Powered Student Performance Predictor

A web app that predicts a student's exam score using a trained Machine Learning model, built with Flask and scikit-learn.

## Problem Statement
Predict academic performance based on study habits, attendance, lifestyle, and engagement factors, and provide simple actionable recommendations.

## Dataset
A public dataset from Kaggle: `StudentPerformanceFactors.csv`, containing student-level records with study and lifestyle attributes and a final `Exam_Score`.

## Features Used
- **Hours_Studied** – maps to "Study Hours Per Day"
- **Attendance** – maps to "Attendance Percentage"
- **Previous_Scores** – maps to "Previous Semester Marks"
- **Sleep_Hours**
- **Tutoring_Sessions**
- **Physical_Activity**
- **Motivation_Level** – used as a proxy for "Assignments Completed" (effort/completion indicator)
- **Extracurricular_Activities** – used as a proxy for "Class Participation" (engagement indicator)

Two of the originally suggested sample features ("Assignments Completed" and "Class Participation") don't exist as direct columns in this dataset, so the closest available behavioral signals were substituted instead, as noted above.

## Model
Two regression models were trained and compared automatically; the best-performing one is saved and used for predictions:

| Model              | R² Score |
|--------------------|----------|
| RandomForest       | 0.605    |
| GradientBoosting   | 0.632    |

**Selected model: GradientBoosting Regressor (R² = 0.632)**

## Tech Stack
- Python, Flask
- pandas, scikit-learn
- Chart.js for visualization
- HTML/CSS for frontend

## Project Structure