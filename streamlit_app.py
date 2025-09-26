import streamlit as st
import pandas as pd
import joblib

# Load your saved model
model = joblib.load("best_model.pkl")

st.title("Titanic Survival Prediction")
st.write("Enter passenger details to predict survival:")

# Input fields
pclass = st.selectbox("Passenger Class (1 = 1st, 2 = 2nd, 3 = 3rd)", [1, 2, 3])
fare = st.number_input("Fare Paid", min_value=0.0, value=32.0, step=0.1)
sex = st.selectbox("Sex", ["male", "female"])

# Convert categorical to numeric as your model expects
sex_map = {"male": 0, "female": 1}
sex_num = sex_map[sex]

# Create DataFrame for prediction
input_df = pd.DataFrame({
    "pclass": [pclass],
    "fare": [fare],
    "sex": [sex_num]
})

# Predict button
if st.button("Predict Survival"):
    prediction = model.predict(input_df)[0]
    probability = model.predict_proba(input_df)[0][prediction]

    if prediction == 1:
        st.success(f"Passenger is likely to **survive** with probability {probability:.2f}")
    else:
        st.error(f"Passenger is likely to **not survive** with probability {probability:.2f}")
