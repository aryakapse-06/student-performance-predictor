from pathlib import Path

import joblib
import pandas as pd

#Load train model
model = joblib.load(Path(__file__).with_name("student_model.pk1"))

print("Student perfomance prediction AI")

#Task user input 
study_hours = float(input("Enter study hours pre day:"))
attendance = float(input("Enter attendance of the students"))
previous_marks = float(input("Enter the pervious matks of the student"))

# prepare input data 
new_student = pd.DataFrame([{
    "study_hours":study_hours,
    "attendance":attendance,
    "previous_marks":previous_marks

}])

#predict result
prediction = model.predict(new_student)
probability = model.predict_proba(new_student)

if prediction[0] == 1:
    print("\n prediction: student pass! ")
else:
    print("\n prediction : student fail!")

print("Prediction confidence:", round(max(probability[0]) * 100, 2), "%")
