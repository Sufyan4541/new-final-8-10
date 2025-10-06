import joblib
import pandas as pd
import numpy as np
import streamlit as st

# --- Configuration ---

# File name for the saved model - ***UPDATED FILENAME***
MODEL_PATH = 'compatible_real_estate_price_predictor.pkl'

# Features your model was trained on (CRITICAL: MUST match your training data)
REQUIRED_FEATURES = [
    'latitude', 'longitude', 'bathrooms', 'area_value', 'bedrooms',
    'city', 'sector', 'purpose', 'area_unit'
]

# --- Model Loading and Prediction ---

@st.cache_resource
def load_model():
    """Loads the pre-trained ML pipeline."""
    try:
        # Load the entire pipeline (preprocessor + regressor)
        pipeline = joblib.load(MODEL_PATH)
        return pipeline
    except FileNotFoundError:
        st.error(f"Error: Model file not found at '{MODEL_PATH}'. Prediction functionality disabled.")
        return None
    except Exception as e:
        # Catch version incompatibility and other loading errors
        st.error(f"Error loading model pipeline: {e}. Please check scikit-learn version compatibility.")
        return None

# Load the model once when the module is imported
MODEL_PIPELINE = load_model()

def predict_price(data: dict) -> float:
    """
    Takes a dictionary of features and returns a price prediction.
    Returns 0.0 if prediction fails (e.g., model failed to load or input error).
    """
    if MODEL_PIPELINE is None:
        return 0.0

    try:
        # Convert the input dictionary to a DataFrame
        input_df = pd.DataFrame([data])
        
        # Ensure columns are in the exact order the model expects
        input_df = input_df[REQUIRED_FEATURES]
        
        # Make the prediction
        prediction = MODEL_PIPELINE.predict(input_df)
        
        # Return the first element of the prediction array
        return float(prediction[0])
    
    except Exception as e:
        st.error(f"Prediction execution failed. Check if all category values (City, Unit, Sector) are known to the model. Error: {e}")
        return 0.0