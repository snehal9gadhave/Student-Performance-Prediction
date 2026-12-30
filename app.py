import streamlit as st
import pandas as pd
import joblib

st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓"
)

st.title("🎓 Student Performance Prediction")
st.write("Predict student pass or fail using Machine Learning.")

# Load trained model
@st.cache_resource
def load_model():
    return joblib.load("student_model (1).pkl")

model = load_model()

st.subheader("Enter Student Details")

study_hours = st.number_input(
    "Study Hours per Week",
    min_value=0.0,
    max_value=100.0,
    value=15.0
)

attendance = st.number_input(
    "Attendance Rate",
    min_value=0.0,
    max_value=100.0,
    value=75.0
)

previous_grades = st.number_input(
    "Previous Grades",
    min_value=0.0,
    max_value=100.0,
    value=60.0
)

activities = st.selectbox(
    "Participation in Extracurricular Activities",
    ["Yes", "No"]
)

parent_education = st.selectbox(
    "Parent Education Level",
    ["High School", "Associate", "Bachelor",
     "Master", "Doctorate"]
)

if st.button("Predict Performance"):

    input_data = pd.DataFrame({
        "Study Hours per Week": [study_hours],
        "Attendance Rate": [attendance],
        "Previous Grades": [previous_grades],
        "Participation in Extracurricular Activities": [activities],
        "Parent Education Level": [parent_education]
    })

    prediction = model.predict(input_data)[0]

    if str(prediction).strip().lower() == "yes":
        st.success("Student is likely to PASS!")
    else:
        st.warning("Student is likely to NOT PASS!")

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(input_data)[0]

        st.write("Prediction Probabilities:")

        for label, probability in zip(model.classes_, probabilities):
            st.write(f"{label}: {probability * 100:.2f}%")
