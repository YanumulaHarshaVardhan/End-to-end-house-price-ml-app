import streamlit as st
import pandas as pd
import joblib
import os
import numpy as np

# Load model
MODEL_PATH = "models/house_price_pipeline.joblib"
pipeline = joblib.load(MODEL_PATH)

# Load dataset to compute means and categories
DATA_PATH = "data/house_data.csv"  # path to your training CSV
df = pd.read_csv(r"F:\house price prediction\house_data.csv")

# Precompute statistics
MEAN_PRICE_PER_SQFT = df['price'] / df['area']
MEAN_PRICE_PER_SQFT = MEAN_PRICE_PER_SQFT.mean()
LOCATION_OPTIONS = df['location'].unique().tolist()

st.title("🏠 House Price Prediction")

# User inputs
area = st.number_input("Area (sqft)", min_value=100,
                       max_value=10000, value=1000)
floors = st.slider("Number of Floors", 1, 10, 1)
bedroom = st.slider("Number of Bedrooms", 1, 10, 2)
bathrooms = st.slider("Number of Bathrooms", 1, 10, 1)
balconies = st.slider("Number of Balconies", 0, 5, 1)
location = st.selectbox("Location", LOCATION_OPTIONS)
garden = st.radio("Garden", ["Yes", "No"])

# Feature engineering
total_sqft = area
sqft_per_bed = area / max(bedroom, 1)
price_per_sqft = MEAN_PRICE_PER_SQFT
garden_flag = 1 if garden == "Yes" else 0
location_grouped = location  # must match training data

input_df = pd.DataFrame([{
    "total_sqft": total_sqft,
    "price_per_sqft": price_per_sqft,
    "sqft_per_bed": sqft_per_bed,
    "floors": floors,
    "bedroom": bedroom,
    "bathrooms": bathrooms,
    "balconies": balconies,
    "garden_flag": garden_flag,
    "location_grouped": location_grouped
}])

# Predict
if st.button("Predict Price"):
    try:
        log_predicted_price = pipeline.predict(input_df)[0]
        predicted_price = np.exp(log_predicted_price)

        st.success(f"Predicted House Price: ₹{predicted_price:,.0f}")
    except Exception as e:
        st.error(f"Prediction failed: {e}")
