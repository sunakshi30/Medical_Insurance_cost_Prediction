import streamlit as st
import pandas as pd
import joblib

# Page title
st.title("Medical Insurance Cost Prediction")

st.write("Enter customer details to predict insurance charges.")

# Load trained model
artifact = joblib.load("models/insurance_model.pkl")

model = artifact["model"]
feature_columns = artifact["feature_columns"]

st.success("Machine Learning Model Loaded Successfully!")

# Input fields
st.header("Enter Customer Details")

age = st.number_input("Age", min_value=18, max_value=100, value=25)

sex = st.selectbox("Gender", ["female", "male"])

bmi = st.number_input("BMI", min_value=10.0, max_value=60.0, value=25.0)

children = st.number_input("Number of Children", min_value=0, max_value=10, value=0)

smoker = st.selectbox("Smoker", ["no", "yes"])

region = st.selectbox(
    "Region",
    ["northeast", "northwest", "southeast", "southwest"]
)
# Prediction button
if st.button("Predict Insurance Cost"):

    # Create customer data
    customer = pd.DataFrame([{
        "age": age,
        "sex": sex,
        "bmi": bmi,
        "children": children,
        "smoker": smoker,
        "region": region
    }])

    # Convert categorical data
    customer = pd.get_dummies(
        customer,
        drop_first=True,
        dtype=int
    )

    # Match training columns
    customer = customer.reindex(
        columns=feature_columns,
        fill_value=0
    )

    # Predict insurance charges
    prediction = model.predict(customer)

    st.success(
        f"Predicted Insurance Charges: ${prediction[0]:,.2f}"
    )