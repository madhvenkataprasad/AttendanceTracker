<<<<<<< HEAD
# Certificate Eligibility Prediction System

An ML-based system to predict student certificate eligibility based on attendance data from Zoom meetings.

## Features

- **Data Loading & Cleaning**: Combines multiple CSV attendance files and cleans messy data
- **Duplicate Merging**: Merges duplicate student entries based on name and aggregates time durations
- **ML Model Training**: Trains a Random Forest classifier to predict certificate eligibility
- **Interactive Prediction**: Predict eligibility for individual students via user input
- **Batch Prediction**: Process multiple students from a CSV file

## Project Structure

```
AttendaceFinder/
├── data_loader.py          # Data loading, cleaning, and feature extraction
├── train_model.py          # ML model training and evaluation
├── test_model.py           # Model testing and prediction
├── main.py                 # Main orchestration script
├── requirements.txt        # Python dependencies
├── README.md              # This file
├── meetinglistdetails_2026_05_29_2026_05_29.csv
├── meetinglistdetails_2026_05_30_2026_05_30.csv
└── models/                # Directory for saved models (created automatically)
    ├── model.pkl
    ├── scaler.pkl
    └── feature_names.pkl
```

## Installation

1. Install required dependencies:
```bash
pip install -r requirements.txt
```

## Usage

### 1. Train the Model

Train the model using the attendance CSV files:

```bash
python main.py --mode train --files meetinglistdetails_2026_05_29_2026_05_29.csv meetinglistdetails_2026_05_30_2026_05_30.csv
```

Optional parameters:
- `--min-minutes`: Minimum minutes required for eligibility (default: 60)
- `--model-type`: Model type - `random_forest` or `logistic_regression` (default: random_forest)

Example:
```bash
python main.py --mode train --min-minutes 90 --model-type random_forest
```

### 2. Interactive Prediction

Predict eligibility for individual students:

```bash
python main.py --mode predict
```

You will be prompted to enter:
- Student Name
- Total Duration (minutes)
- Number of Sessions Attended
- Is Guest? (yes/no)
- Join Hour (optional)
- Join Day (optional)
- Has Email? (optional)

### 3. Batch Prediction

Predict eligibility for multiple students from a CSV file:

```bash
python main.py --mode batch --batch-csv students_data.csv
```

The CSV file should contain columns: `Total Duration (minutes)`, `Session Count`, `Guest`, `Email`, etc.

## Module Usage

### Using data_loader.py directly

```python
from data_loader import load_and_clean_data, merge_duplicates_by_name, create_eligibility_label, prepare_data_for_training

# Load and clean data
file_paths = ['file1.csv', 'file2.csv']
cleaned_df = load_and_clean_data(file_paths)

# Merge duplicates
merged_df = merge_duplicates_by_name(cleaned_df)

# Create eligibility labels
labeled_df = create_eligibility_label(merged_df, min_minutes=60)

# Prepare features for ML
X, y, feature_names = prepare_data_for_training(labeled_df)
```

### Using train_model.py directly

```python
from train_model import train_model, save_model, load_model

# Train model
model, scaler, X_train, X_test, y_train, y_test = train_model(X, y, model_type='random_forest')

# Save model
save_model(model, scaler, feature_names)

# Load model
model, scaler, feature_names = load_model()
```

### Using test_model.py directly

```python
from test_model import predict_eligibility, interactive_prediction, batch_prediction

# Interactive prediction
interactive_prediction()

# Batch prediction
batch_prediction('students_data.csv')

# Single prediction
student_data = {
    'Total Duration (minutes)': 120,
    'Session Count': 2,
    'Avg Duration per Session': 60,
    'Is Guest': 0,
    'Join Hour': 14,
    'Join Day': 2,
    'Has Email': 1
}
prediction, probability = predict_eligibility(model, scaler, feature_names, student_data)
```

## Features Used for Prediction

The model uses the following features:
- **Total Duration (minutes)**: Sum of all attendance durations
- **Session Count**: Number of sessions attended
- **Avg Duration per Session**: Average duration per session
- **Is Guest**: Whether the student is a guest (0 or 1)
- **Join Hour**: Hour of day when student joined (0-23)
- **Join Day**: Day of week when student joined (0-6, 0=Monday)
- **Has Email**: Whether the student has an email (0 or 1)

## Eligibility Criteria

By default, students are considered eligible if their total attendance duration is >= 60 minutes. This threshold can be adjusted using the `--min-minutes` parameter.

## Model Performance

The system uses a Random Forest classifier with:
- 100 estimators
- Maximum depth of 10
- Balanced class weights
- 5-fold cross-validation

## Notes

- The system automatically creates a `models/` directory to save trained models
- Duplicate student entries are merged based on name, and their durations are summed
- The model handles missing values by filling them with 0
- Guest status and email presence are encoded as binary features
=======
# AttendanceTracker
>>>>>>> f829cf8cd7e49a418dcee2d486e1ee2b16edf22c
