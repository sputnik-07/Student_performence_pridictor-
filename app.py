"""Streamlit app: predict a student's exam score from their habits.
Run:  streamlit run app.py   (after running train_model.py once)
"""
import joblib
import pandas as pd
import streamlit as st

st.set_page_config(page_title="Exam Score Predictor", page_icon="🎓")
st.title("🎓 Student Exam Score Predictor")
st.caption("Enter a student's habits and the model estimates their exam score.")


@st.cache_resource
def load_model():
    return joblib.load("exam_model.joblib")


@st.cache_data
def load_data():
    return pd.read_csv("student_habits_performance.csv")


model, data = load_model(), load_data()

col1, col2 = st.columns(2)
with col1:
    age = st.slider("Age", 17, 24, 20)
    gender = st.selectbox("Gender", ["Female", "Male", "Other"])
    study = st.slider("Study hours per day", 0.0, 10.0, 3.5, 0.1)
    social = st.slider("Social media hours per day", 0.0, 10.0, 2.5, 0.1)
    netflix = st.slider("Netflix hours per day", 0.0, 8.0, 1.8, 0.1)
    attendance = st.slider("Attendance (%)", 0.0, 100.0, 85.0, 1.0)
    sleep = st.slider("Sleep hours per night", 0.0, 12.0, 6.5, 0.1)
with col2:
    job = st.selectbox("Part-time job", ["No", "Yes"])
    diet = st.selectbox("Diet quality", ["Poor", "Fair", "Good"])
    exercise = st.slider("Exercise days per week", 0, 7, 3)
    parent_edu = st.selectbox("Parental education", ["High School", "Bachelor", "Master"])
    internet = st.selectbox("Internet quality", ["Poor", "Average", "Good"])
    mental = st.slider("Mental health rating (1-10)", 1, 10, 5)
    extra = st.selectbox("Extracurricular participation", ["No", "Yes"])

if st.button("Predict exam score", type="primary"):
    row = pd.DataFrame([{
        "age": age, "gender": gender, "study_hours_per_day": study,
        "social_media_hours": social, "netflix_hours": netflix,
        "part_time_job": job, "attendance_percentage": attendance,
        "sleep_hours": sleep, "diet_quality": diet, "exercise_frequency": exercise,
        "parental_education_level": parent_edu, "internet_quality": internet,
        "mental_health_rating": mental, "extracurricular_participation": extra,
    }])
    score = float(min(max(model.predict(row)[0], 0), 100))  # scores are 0-100
    st.metric("Predicted exam score", f"{score:.1f} / 100")
    st.progress(int(score))
    avg = data["exam_score"].mean()
    st.write(f"Dataset average: **{avg:.1f}** — this student is predicted "
             f"**{abs(score - avg):.1f} points {'above' if score >= avg else 'below'}** it.")

with st.expander("Explore the dataset"):
    st.write(data.describe())
    st.scatter_chart(data, x="study_hours_per_day", y="exam_score")
