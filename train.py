from pathlib import Path

import pandas as pd

import matplotlib.pyplot as plt
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix

#Load dataset
data = pd.read_csv(Path(__file__).with_name("text.csv"))

print("Dataset")
print(data.head())

#Separate features and target

X = data[["study_hours","attendance","previous_marks"]]
y = data["result"]

#Spilt dataset into training and testing
X_train , X_test , y_train, y_test = train_test_split(
    X, y , test_size=0.2 ,random_state=42, stratify=y
)

#create machine learning model 
model = RandomForestClassifier(
    n_estimators=100,
    random_state=42
)

#Train the model
model.fit(X_train,y_train)

print("\n Model training completed")

#testing model 
predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print("\nModel Accuracy:", accuracy * 100, "%")

print(classification_report(y_test,predictions,zero_division=0))

#Confusion matrix

cm = confusion_matrix(y_test,predictions)
print("\n confusion_matrix:")
print(cm)

#Save trained model
joblib.dump(model,Path(__file__).with_name("student_model.pk1"))

print("\n Model saved successfully !")

#Feature importance
importance = model.feature_importances_

plt.bar(X.columns, importance)
plt.title("Feature importance")
plt.xlabel("student feature")
plt.ylabel("Importance")
plt.show()
