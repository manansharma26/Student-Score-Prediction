# Student Score Prediction using Python

## Project objective
Explore student performance data and predict a student's final exam score from:
- Study hours per day
- Attendance percentage
- Previous exam score
- Assignment score

## Technologies
- **Pandas:** loading, cleaning, inspecting, and handling tabular data
- **NumPy:** numerical operations
- **Matplotlib and Seaborn:** exploratory data analysis (EDA) charts
- **Scikit-learn:** train/test split and Linear Regression

## Dataset
`student_scores.csv` contains 250 sample student records. It is synthetic sample data created for this project, not real student records.

## How to run
1. Install Python.
2. Open a terminal in this project folder.
3. Install dependencies:
   ```bash
   pip install -r requirements.txt
   ```
4. Run:
   ```bash
   python student_score_prediction.py
   ```
5. Enter the student's details when prompted.

## EDA outputs
The program creates an `eda_outputs` folder containing:
- `score_distribution.png`
- `study_hours_vs_score.png`
- `correlation_heatmap.png`

## Model evaluation
The program prints:
- MAE: average absolute prediction error
- RMSE: error measure that penalizes larger mistakes
- R-squared: proportion of score variation explained by the model

## Important note
This is a beginner educational project. The sample dataset and model are not suitable for real academic decisions. A real deployment would require representative, consented student data and careful validation.
