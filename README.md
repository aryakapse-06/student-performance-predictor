# Student Performance Predictor

This Python command-line app uses a random forest to predict whether a student will pass or fail. Enter daily study hours, attendance, and previous marks to see the prediction and the model's confidence score.

## Quick start

Open a terminal in the project folder. These commands use Windows PowerShell and Python 3.9 (the tested version).

### 1. Set up the environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

On macOS or Linux, use `python3 -m venv .venv` and activate with `source .venv/bin/activate`.

### 2. Train the model

```powershell
python train.py
```

`train.py` reads `text.csv`, prints test accuracy and a classification report, and saves the trained model to `student_model.pk1`. Training again overwrites that file. Close the feature importance chart to return to the terminal.

### 3. Make a prediction

```powershell
python predict.py
```

Enter each number when prompted. Use the same scale as the training data and omit the percent sign.

| Input | Meaning | Example |
| --- | --- | ---: |
| `study_hours` | Hours studied per day (0 to 24) | 6 |
| `attendance` | Attendance percentage (0 to 100) | 85 |
| `previous_marks` | Previous exam score (0 to 100) | 75 |

With the example inputs above, a model trained on the included dataset produced the following output.

```text
Prediction: Pass
Prediction confidence: 99.0%
```

## How the model works

The `result` column in `text.csv` uses `1` for pass and `0` for fail. The training script splits the 20 records into 16 training examples and 4 test examples while preserving the proportion of each class. It trains a scikit-learn `RandomForestClassifier` with 100 trees. Both the split and the classifier use a random seed of 42 for reproducibility.

## Tests

Run the input validation and missing model tests from the project folder.

~~~powershell
python -m unittest -v
~~~

## Limitations

With only four test examples, one changed prediction shifts accuracy by 25 percentage points. The confidence score is the model's estimated probability for the predicted class. This small dataset cannot establish how reliable that estimate is for real students. Use this project for learning and experimentation.
