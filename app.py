import pandas as pd
import streamlit as st
import joblib

# Load model
model = joblib.load("models/fraud_model.pkl")

# Load dataset
df = pd.read_csv("data/creditcard.csv")

st.title("💳 Credit Card Fraud Detection")

st.write("Select a transaction to test:")

# Dropdown to select row
row_index = st.slider("Select Transaction Index", 0, len(df)-1, 0)

sample = df.iloc[row_index]

st.write("### Transaction Details")
st.write(sample)

# Prepare input
X_sample = sample.drop("Class").values.reshape(1, -1)

if st.button("Predict"):
    prediction = model.predict(X_sample)[0]

    if prediction == 1:
        st.error("🚨 Fraudulent Transaction")
    else:
        st.success("✅ Legitimate Transaction")