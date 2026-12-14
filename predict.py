from pathlib import Path

import joblib
import pandas as pd


def main():
    model = joblib.load(Path(__file__).with_name("student_model.pk1"))
    print("Student Performance Predictor")
    student = {
        "study_hours": float(input("Study hours per day: ")),
        "attendance": float(input("Attendance (%): ")),
        "previous_marks": float(input("Previous marks: ")),
    }

    probabilities = model.predict_proba(pd.DataFrame([student]))[0]
    best = probabilities.argmax()
    result = "Pass" if model.classes_[best] == 1 else "Fail"
    print(f"Prediction: {result}")
    print(f"Prediction confidence: {probabilities[best]:.1%}")


if __name__ == "__main__":
    main()
