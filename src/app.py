import streamlit as st
import joblib
import numpy as np

model = joblib.load("models/house_price_model.pkl")

st.title("🏠 House Price Prediction Dashboard")

st.write("Enter house details to predict price.")

area = st.number_input("Area (sqft)")
bedrooms = st.number_input("Bedrooms")
bathrooms = st.number_input("Bathrooms")
age = st.number_input("House Age")

if st.button("Predict Price"):

    features = np.array([[area,bedrooms,bathrooms,age]])
    prediction = model.predict(features)

    st.success(f"Predicted House Price: ${prediction[0]:,.2f}")