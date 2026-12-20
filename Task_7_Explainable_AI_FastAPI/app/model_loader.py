import joblib
from pathlib import Path

# Project's main directory
BASE_DIR = Path(__file__).resolve().parent.parent.parent

# Week 5 model path
MODEL_PATH = (
    BASE_DIR
    / "Task_5_Regression_Payment_Date_Prediction"
    / "best_ridge_model.pkl"
)

# Load trained model
model = joblib.load(MODEL_PATH)

print("Ridge model loaded successfully!")