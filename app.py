import streamlit as st
import pandas as pd
import json
from joblib import load
import matplotlib.pyplot as plt
import seaborn as sns
import os

# ------------------- PAGE CONFIG -------------------
st.set_page_config(page_title="Student Grade Predictor", layout="wide")

# ------------------- LOAD MODELS -------------------
model_with = load("models/model_with_exam.pkl")
model_without = load("models/model_without_exam.pkl")

with open("models/feature_columns_with.json") as f:
    cols_with = json.load(f)

with open("models/feature_columns_without.json") as f:
    cols_without = json.load(f)

# ------------------- UI HEADER -------------------
st.markdown("<h1 style='text-align:center;'>🎓 Student Grade Predictor</h1>", unsafe_allow_html=True)
st.markdown("<hr>", unsafe_allow_html=True)

# ------------------- MODEL SELECTION -------------------
model_choice = st.selectbox(
    "📊 Select Prediction Model",
    [
        "📘 Predict using full academic record (with exams)",
        "📊 Predict using habits only (no exam scores)"
    ]
)

# ------------------- INPUT FIELDS -------------------
st.subheader("📋 Enter Student Details")

col1, col2 = st.columns(2)

with col1:
    study_hours = st.slider("Study Hours", 0, 12, 4)
    sleep_hours = st.slider("Sleep Hours", 0, 12, 6)
    assignment = st.slider("Assignment Score", 0, 100, 50)
    participation = st.slider("Participation Score", 0, 100, 60)

with col2:
    attendance = st.slider("Attendance (%)", 0, 100, 75)

    if "full academic record" in model_choice:
        midterm = st.slider("Midterm Score", 0, 100, 55)
        final_exam = st.slider("Final Exam Score", 0, 100, 60)

# Common fields
gender = st.selectbox("Gender", ["Male", "Female"])
internet = st.selectbox("Internet Access", ["Yes", "No"])
extra = st.selectbox("Extra Classes", ["Yes", "No"])
parent_edu = st.selectbox(
    "Parent Education",
    ["High School", "Bachelor", "Master", "PhD"]
)

# ------------------- MODEL SWITCH -------------------
if "full academic record" in model_choice:
    model = model_with
    feature_cols = cols_with
    cm_path = "results/confusion_matrix_with_exam.png"
    model_type = "full"
else:
    model = model_without
    feature_cols = cols_without
    cm_path = "results/confusion_matrix_without_exam.png"
    model_type = "habits"

# ------------------- PREDICTION -------------------
if st.button("🚀 Predict Grade"):

    input_dict = {
        "study_hours": study_hours,
        "attendance": attendance,
        "sleep_hours": sleep_hours,
        "assignment_score": assignment,
        "participation_score": participation,
        "gender": gender,
        "internet_access": internet,
        "extra_classes": extra,
        "parent_education": parent_edu
    }

    if model_type == "full":
        input_dict["midterm_score"] = midterm
        input_dict["final_exam_score"] = final_exam

    input_df = pd.DataFrame([input_dict])

    # Encoding
    input_df = pd.get_dummies(input_df)

    # Match training columns
    input_df = input_df.reindex(columns=feature_cols, fill_value=0)

    # Prediction (ONLY ONCE ✅)
    prediction = model.predict(input_df)[0]

    # ------------------- RESULT -------------------
    st.subheader("🎯 Prediction Result")

    if prediction == "A":
        st.success("Grade: A 🌟 Excellent")
    elif prediction == "B":
        st.success("Grade: B 👍 Good")
    elif prediction == "C":
        st.warning("Grade: C ⚠ Average")
    else:
        st.error("Grade: D ❌ Needs Improvement")

    # ⚠️ Habits model disclaimer
    if model_type == "habits":
        st.warning("⚠️ This model uses only lifestyle data. Predictions may be less accurate and tend toward average grades.")

# ------------------- KEY INSIGHTS -------------------
st.markdown("---")
st.markdown("## 📊 Key Insights")

if model_type == "full":
    st.write("📌 Final exam score has highest impact")
    st.write("📌 Midterm strongly influences grade")
    st.write("📌 Academic performance dominates prediction")
else:
    st.write("📌 Attendance is very important")
    st.write("📌 Study hours affect performance")
    st.write("📌 Sleep impacts focus")
    st.write("📌 Predictions are less accurate without exam data")

# ------------------- FEATURE IMPORTANCE -------------------
st.markdown("---")
st.markdown("## 📈 Feature Importance")

if hasattr(model, "feature_importances_"):
    importance = model.feature_importances_

    imp_df = pd.DataFrame({
        "Feature": feature_cols,
        "Importance": importance
    }).sort_values(by="Importance", ascending=False).head(8)

# ---- ADD THIS LINE HERE ----
    def clean_feature_name(name):
        if "gender_" in name:
            return "Gender"
        elif "internet_access_" in name:
            return "Internet Access"
        elif "extra_classes_" in name:
            return "Extra Classes"
        elif "parent_education_" in name:
            return "Parent Education"
        elif "study_hours" in name:
            return "Study Hours"
        elif "sleep_hours" in name:
            return "Sleep Hours"
        elif "attendance" in name:
            return "Attendance"
        elif "assignment_score" in name:
            return "Assignment Score"
        elif "participation_score" in name:
            return "Participation"
        elif "midterm_score" in name:
            return "Midterm Score"
        elif "final_exam_score" in name:
            return "Final Exam Score"
        else:
            return name

# APPLY CLEANING
    imp_df["Feature"] = imp_df["Feature"].apply(clean_feature_name)

# 🔥 IMPORTANT: merge duplicates (very important)
    imp_df = imp_df.groupby("Feature", as_index=False)["Importance"].sum()

# sort again after grouping
    imp_df = imp_df.sort_values(by="Importance", ascending=False).head(8)

    fig, ax = plt.subplots(figsize=(6, 4))
    sns.barplot(x="Importance", y="Feature", data=imp_df, ax=ax)
    ax.set_title("Top Influencing Factors")

    st.pyplot(fig)

# ------------------- CONFUSION MATRIX -------------------
st.markdown("---")
st.markdown("## 🧾 Confusion Matrix")

if os.path.exists(cm_path):
    st.image(cm_path, use_container_width=True)
else:
    st.info("Confusion matrix not found.")

# ------------------- FOOTER -------------------
st.markdown("---")
st.caption("Built using Machine Learning • Streamlit App")