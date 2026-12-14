from pathlib import Path

import joblib
import pandas as pd


def read_number(prompt, maximum):
    while True:
        try:
            value = float(input(prompt))
            if 0 <= value <= maximum:
                return value
        except ValueError:
            pass
        print(f"Enter a number between 0 and {maximum}.")


def main():
    try:
        model = joblib.load(Path(__file__).with_name("student_model.pk1"))
    except FileNotFoundError:
        raise SystemExit("Model missing. Run python train.py first.") from None

    print("Student Performance Predictor")
    student = {
        "study_hours": read_number("Study hours per day: ", 24),
        "attendance": read_number("Attendance (%): ", 100),
        "previous_marks": read_number("Previous marks (out of 100): ", 100),
    }

    probabilities = model.predict_proba(pd.DataFrame([student]))[0]
    best = probabilities.argmax()
    result = "Pass" if model.classes_[best] == 1 else "Fail"
    print(f"Prediction: {result}")
    print(f"Prediction confidence: {probabilities[best]:.1%}")


if __name__ == "__main__":
    main()
