import os
import joblib
import pandas as pd
import numpy as np
from typing import Union, Optional
from pydantic import BaseModel, Field
from fastapi import FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from contextlib import asynccontextmanager

# Exact 11 features in required column order
FEATURE_COLUMNS = [
    "Gender",
    "Age",
    "Family_background",
    "Relationship_status",
    "Marital_status",
    "Living_style",
    "Current_semester",
    "CGPA",
    "friend_circle",
    "Cost_without_study",
    "Home_division"
]

# Path to the trained CatBoost pipeline
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODEL_PATH = os.path.join(BASE_DIR, "tuned_catboost.pkl")
if not os.path.exists(MODEL_PATH):
    alt_path = os.path.join(BASE_DIR, "tuned_catboost (1).pkl")
    if os.path.exists(alt_path):
        MODEL_PATH = alt_path

pipeline = None

@asynccontextmanager
async def lifespan(app: FastAPI):
    global pipeline
    try:
        if not os.path.exists(MODEL_PATH):
            raise FileNotFoundError(f"Model file not found at: {MODEL_PATH}")
        pipeline = joblib.load(MODEL_PATH)
        print(f"[FastAPI] CatBoost model pipeline loaded successfully from {MODEL_PATH}")
    except Exception as e:
        print(f"[FastAPI] Critical: Failed to load CatBoost model: {e}")
        pipeline = None
    yield

app = FastAPI(
    title="Student Depression Prediction ML Service",
    description="FastAPI service serving the trained CatBoost imblearn pipeline for student depression risk prediction.",
    version="1.0.0",
    lifespan=lifespan
)

# Enable CORS for local cross-service communication
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Pydantic input schema validating exactly the 11 features
class StudentPredictionInput(BaseModel):
    Gender: str = Field(..., description="Student gender")
    Age: Union[int, float] = Field(..., description="Student age in years", ge=10, le=120)
    Family_background: str = Field(..., description="Family / household background classification")
    Relationship_status: str = Field(..., description="Interpersonal relationship status")
    Marital_status: str = Field(..., description="Marital status")
    Living_style: str = Field(..., description="Residential living accommodation style")
    Current_semester: Union[int, float] = Field(..., description="Enrolled semester level", ge=1, le=30)
    CGPA: float = Field(..., description="Cumulative GPA", ge=0.0, le=5.0)
    friend_circle: str = Field(..., description="Friend circle / peer network status")
    Cost_without_study: Union[int, float] = Field(..., description="Monthly expenses non-academic", ge=0)
    Home_division: str = Field(..., description="Home division / geographic region")

    model_config = {
        "json_schema_extra": {
            "example": {
                "Gender": "Male",
                "Age": 22,
                "Family_background": "Moderate",
                "Relationship_status": "Single",
                "Marital_status": "Unmarried",
                "Living_style": "With Family",
                "Current_semester": 6,
                "CGPA": 3.45,
                "friend_circle": "Average",
                "Cost_without_study": 14000,
                "Home_division": "Dhaka"
            }
        }
    }

@app.get("/health", tags=["Health"])
def health_check():
    """
    Check if the ML service is online and the CatBoost pipeline is loaded in memory.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CatBoost model pipeline is not loaded."
        )
    
    return {
        "status": "ok",
        "service": "catboost-ml-prediction-service",
        "model_loaded": True,
        "features_count": len(FEATURE_COLUMNS),
        "features": FEATURE_COLUMNS
    }

@app.post("/predict", tags=["Prediction"])
def predict(input_data: StudentPredictionInput):
    """
    Run inference on exactly 11 tabular features using the trained CatBoost pipeline.
    """
    if pipeline is None:
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="CatBoost model pipeline is not available."
        )
    
    try:
        data_dict = input_data.model_dump()

        # Build DataFrame with exact 11 columns in the exact specified order
        row = {col: data_dict[col] for col in FEATURE_COLUMNS}
        df = pd.DataFrame([row], columns=FEATURE_COLUMNS)

        # Enforce correct numerical types
        df["Age"] = pd.to_numeric(df["Age"])
        df["Current_semester"] = pd.to_numeric(df["Current_semester"])
        df["CGPA"] = pd.to_numeric(df["CGPA"])
        df["Cost_without_study"] = pd.to_numeric(df["Cost_without_study"])

        # Execute prediction using the full pipeline (ColumnTransformer + SMOTE + CatBoost)
        raw_pred = pipeline.predict(df)[0]
        prediction = int(raw_pred)
        result = "Yes" if prediction == 1 else "No"

        # Calculate predicted class probability if supported
        probability = None
        if hasattr(pipeline, "predict_proba"):
            probs = pipeline.predict_proba(df)[0]
            # Probability for class 1 (Depression: Yes)
            if len(probs) > 1:
                probability = float(round(probs[1], 4))
            else:
                probability = float(round(probs[0], 4))

        return {
            "prediction": prediction,
            "result": result,
            "probability": probability,
            "message": f"Depression prediction: {result}"
        }

    except Exception as e:
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Prediction pipeline error: {str(e)}"
        )
