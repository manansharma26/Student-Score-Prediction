"""
Student Score Prediction Project
Uses pandas, NumPy, exploratory data analysis (EDA), and Linear Regression.

Run:
    pip install -r requirements.txt
    python student_score_prediction.py

The included dataset is synthetic and intended for learning.
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

DATA_FILE = "student_scores.csv"
OUTPUT_DIR = "eda_outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    """Load the student dataset and perform basic checks."""
    data = pd.read_csv(DATA_FILE)
    print("\n--- First five rows ---")
    print(data.head())
    print("\n--- Dataset information ---")
    print(data.info())
    print("\n--- Missing values ---")
    print(data.isnull().sum())
    print("\n--- Statistical summary ---")
    print(data.describe())
    return data


def perform_eda(data):
    """Explore distributions, relationships, and correlations."""
    sns.set_theme(style="whitegrid")

    # Distribution of final scores
    plt.figure(figsize=(8, 5))
    sns.histplot(data["final_exam_score"], bins=20, kde=True)
    plt.title("Distribution of Final Exam Scores")
    plt.xlabel("Final exam score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "score_distribution.png"))
    plt.close()

    # Study hours versus final score
    plt.figure(figsize=(8, 5))
    sns.scatterplot(
        data=data, x="study_hours_per_day", y="final_exam_score"
    )
    sns.regplot(
        data=data, x="study_hours_per_day", y="final_exam_score",
        scatter=False, color="red"
    )
    plt.title("Study Hours vs Final Exam Score")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "study_hours_vs_score.png"))
    plt.close()

    # Correlation heatmap
    plt.figure(figsize=(8, 6))
    sns.heatmap(data.corr(numeric_only=True), annot=True, cmap="coolwarm",
                fmt=".2f")
    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "correlation_heatmap.png"))
    plt.close()

    print(f"\nEDA charts saved in: {OUTPUT_DIR}/")


def train_model(data):
    """Train and evaluate a Linear Regression prediction model."""
    features = [
        "study_hours_per_day",
        "attendance_percentage",
        "previous_exam_score",
        "assignment_score"
    ]
    X = data[features]
    y = data["final_exam_score"]

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    predictions = model.predict(X_test)

    mae = mean_absolute_error(y_test, predictions)
    rmse = np.sqrt(mean_squared_error(y_test, predictions))
    r2 = r2_score(y_test, predictions)

    print("\n--- Model Evaluation ---")
    print(f"Mean Absolute Error (MAE): {mae:.2f}")
    print(f"Root Mean Squared Error (RMSE): {rmse:.2f}")
    print(f"R-squared (R2): {r2:.3f}")

    print("\n--- Feature Coefficients ---")
    for feature, coefficient in zip(features, model.coef_):
        print(f"{feature}: {coefficient:.2f}")

    return model, features


def predict_student_score(model, features):
    """Take student details and predict the expected final score."""
    print("\n--- Predict a Student's Score ---")
    try:
        values = {
            "study_hours_per_day": float(input("Study hours per day (0-24): ")),
            "attendance_percentage": float(input("Attendance percentage (0-100): ")),
            "previous_exam_score": float(input("Previous exam score (0-100): ")),
            "assignment_score": float(input("Assignment score (0-10): "))
        }

        if not (0 <= values["study_hours_per_day"] <= 24):
            raise ValueError("Study hours must be between 0 and 24.")
        if not (0 <= values["attendance_percentage"] <= 100):
            raise ValueError("Attendance must be between 0 and 100.")
        if not (0 <= values["previous_exam_score"] <= 100):
            raise ValueError("Previous exam score must be between 0 and 100.")
        if not (0 <= values["assignment_score"] <= 10):
            raise ValueError("Assignment score must be between 0 and 10.")

        student = pd.DataFrame([values], columns=features)
        predicted = float(np.clip(model.predict(student)[0], 0, 100))
        print(f"\nPredicted final exam score: {predicted:.1f}/100")
    except ValueError as error:
        print(f"Invalid input: {error}")


def main():
    data = load_data()
    perform_eda(data)
    model, features = train_model(data)
    predict_student_score(model, features)


if __name__ == "__main__":
    main()
