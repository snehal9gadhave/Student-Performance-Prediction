import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Student Performance Prediction",
                   page_icon="🎓")

st.title("🎓 Student Performance Prediction")
st.write("Predict student pass or fail using Machine Learning.")

model = joblib.load("student_model (1).pkl")

st.subheader("Enter Student Details")

study_hours = st.number_input(
    "Study Hours per Week", 0.0, 100.0, 15.0
)

attendance = st.number_input(
    "Attendance Rate", 0.0, 100.0, 75.0
)

previous_grades = st.number_input(
    "Previous Grades", 0.0, 100.0, 60.0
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

    if prediction == "Yes":
        st.success("Student is likely to PASS")
    else:
        st.warning("Student is likely to NOT PASS")
